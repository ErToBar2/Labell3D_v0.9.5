"""Bounded spawn workers, adaptive resource limits and retryable camera jobs.

Only one task is in flight per worker. A failed task is retried after reducing
concurrency; repeated failures stop the run rather than omit an input.
"""
from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
import os
from pathlib import Path
import queue
import subprocess
import time
import traceback

import psutil

# Module parameters. Explicit configuration overrides take precedence.
EXECUTION_MODULE_WORKERS_SETTING = 2
EXECUTION_MODULE_MAXIMUM_SETTING = 12
EXECUTION_MODULE_MINIMUM_RAM_GB_SETTING = 12.0
EXECUTION_MODULE_MINIMUM_GPU_GB_SETTING = 2.0
EXECUTION_DEFAULT_TERMINATE = False
EXECUTION_HEADROOM_SAMPLE_CPU_PERCENT_THRESHOLD = 80
EXECUTION_HEADROOM_SAMPLE_GET_GPU_PERCENT_100_THRESHOLD = 85
EXECUTION_HEADROOM_SAMPLE_RAM_AVAILABLE_GB_THRESHOLD = 6
EXECUTION_DEFAULT_GPU_PERCENT = 100
EXECUTION_RUN_NOW_LAST_SAMPLE_THRESHOLD = 5
EXECUTION_RUN_TIME_MONOTONIC_LAST_EMIT_THRESHOLD = 5
EXECUTION_DEFAULT_TIMEOUT = 2
EXECUTION_DEFAULT_TIMEOUT_2 = 0.2
EXECUTION_RUN_SINCE_ADJUST_THRESHOLD = 2



class ExportStopped(Exception):
    """Cooperative stop after all in-flight camera checkpoints are committed."""


@dataclass
class Options:
    workers: int = EXECUTION_MODULE_WORKERS_SETTING
    maximum: int = EXECUTION_MODULE_MAXIMUM_SETTING
    adaptive: bool = True
    interval: float = 30.
    cooldown: float = 120.
    retries: int = 3
    timeout: float = 900.
    minimum_ram_gb: float = EXECUTION_MODULE_MINIMUM_RAM_GB_SETTING
    minimum_gpu_gb: float = EXECUTION_MODULE_MINIMUM_GPU_GB_SETTING
    stop_file: str | None = None


def resources():
    memory=psutil.virtual_memory()
    result=dict(cpu_percent=psutil.cpu_percent(),ram_available_gb=memory.available/2**30,
                gpu_free_gb=None,gpu_percent=None)
    try:
        values=subprocess.run(['nvidia-smi','--query-gpu=memory.total,memory.used,utilization.gpu',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=True).stdout.splitlines()[0].split(',')
        total,used,util=map(float,values)
        result.update(gpu_free_gb=(total-used)/1024,gpu_percent=util)
    except (OSError,subprocess.SubprocessError,ValueError,IndexError):
        pass
    return result


def pressure(sample,options):
    return sample['ram_available_gb']<options.minimum_ram_gb or (
        sample.get('gpu_free_gb') is not None and sample['gpu_free_gb']<options.minimum_gpu_gb)


def headroom(sample,options):
    # Reserve capacity for the reviewer, operating system and independent audit.
    return (sample['cpu_percent']<EXECUTION_HEADROOM_SAMPLE_CPU_PERCENT_THRESHOLD and sample['ram_available_gb']>options.minimum_ram_gb+EXECUTION_HEADROOM_SAMPLE_RAM_AVAILABLE_GB_THRESHOLD and
            sample.get('gpu_free_gb') is not None and sample['gpu_free_gb']>options.minimum_gpu_gb+1 and
            sample.get('gpu_percent',EXECUTION_DEFAULT_GPU_PERCENT)<EXECUTION_HEADROOM_SAMPLE_GET_GPU_PERCENT_100_THRESHOLD)


def _worker(inbox,outbox,initializer,handler,arguments,parent_pid,parent_created):
    try:
        state=initializer(*arguments)
        outbox.put(('ready',os.getpid(),None,{'renderer':getattr(state,'renderer_name',None)}))
    except BaseException:
        outbox.put(('init_error',os.getpid(),None,traceback.format_exc()));return
    try:
        while True:
            try:task=inbox.get(timeout=EXECUTION_DEFAULT_TIMEOUT)
            except queue.Empty:
                try:
                    if abs(psutil.Process(parent_pid).create_time()-parent_created)>1:return
                except psutil.Error:return
                continue
            if task is None:return
            key,value=task;started=time.monotonic()
            try:
                result=handler(state,value)
                outbox.put(('done',os.getpid(),key,dict(value=result,seconds=time.monotonic()-started)))
            except BaseException:
                outbox.put(('error',os.getpid(),key,traceback.format_exc()))
                # Restart this process to clear a damaged GPU context or memory.
                return
    finally:
        if hasattr(state,'close'):state.close()


def run(tasks,initializer,handler,arguments,options,on_result,on_event,resource_reader=resources):
    """Run unique (key, value) tasks, preserving completion on worker loss."""
    tasks=list(tasks)
    if len({key for key,_ in tasks})!=len(tasks):raise ValueError('Duplicate camera task')
    if not 1<=options.workers<=options.maximum:raise ValueError('Invalid worker limits')
    pending=deque(tasks);attempts={};workers={};done=set();failures=0
    ctx=mp.get_context('spawn');outbox=ctx.Queue();limit=options.workers
    parent=psutil.Process();last_adjust=time.monotonic();last_sample=0.;last_emit=0.
    since_adjust=0;sample={};stopping=False;initialization_failures=0
    # Spawned workers must not each start a full BLAS/OpenMP thread pool.
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'

    def event(kind,**extra):
        on_event(dict(event=kind,workers=len(workers),worker_limit=limit,
            busy_workers=sum(w['task'] is not None for w in workers.values()),
            completed=len(done),total=len(tasks),pending=len(pending),retries=failures,
            resources=sample,**extra))

    def retire(pid,terminate=EXECUTION_DEFAULT_TERMINATE):
        w=workers.pop(pid);p=w['process']
        if terminate and p.is_alive():p.terminate()
        elif p.is_alive():w['inbox'].put(None)
        p.join(timeout=5)
        if p.is_alive():p.terminate();p.join(timeout=5)
        w['inbox'].close();w['inbox'].cancel_join_thread()

    def failed(task,detail):
        nonlocal limit,failures,last_adjust,since_adjust
        limit=max(1,limit//2);failures+=1;last_adjust=time.monotonic();since_adjust=0
        key,value=task;attempts[key]=attempts.get(key,0)+1
        event('retry',camera=key,attempt=attempts[key],error=detail)
        if attempts[key]>options.retries:
            raise RuntimeError(f'Camera {key} failed repeatedly; committed cameras preserved.\n{detail}')
        pending.appendleft(task)

    try:
        while pending or workers:
            now=time.monotonic()
            if options.stop_file and Path(options.stop_file).exists():stopping=True
            if now-last_sample>=EXECUTION_RUN_NOW_LAST_SAMPLE_THRESHOLD:
                sample=resource_reader();last_sample=now
                if pressure(sample,options) and limit>1:
                    limit=max(1,limit//2);last_adjust=now;since_adjust=0;event('reduce_resources')
                interval=options.cooldown if failures else options.interval
                if (options.adaptive and pending and not stopping and now-last_adjust>=interval and
                    since_adjust>=max(EXECUTION_RUN_SINCE_ADJUST_THRESHOLD,limit) and limit<options.maximum and headroom(sample,options)):
                    limit=min(options.maximum,limit+max(1,limit//2));last_adjust=now;since_adjust=0;event('increase')
            for pid,w in list(workers.items()):
                if not w['process'].is_alive():
                    # Drain any buffered result before interpreting process death.
                    if now-w.get('dead_since',now)<1:
                        w.setdefault('dead_since',now);continue
                    task=w['task'];retire(pid)
                    if task:failed(task,'Worker exited without a completion message')
                    elif not w['ready']:
                        initialization_failures+=1;limit=max(1,limit//2)
                        if initialization_failures>options.retries:raise RuntimeError('Worker initialization repeatedly failed')
                    continue
                if now-w['started']>options.timeout:
                    task=w['task'];retire(pid,True)
                    if task:failed(task,'Worker timeout')
                    else:raise RuntimeError('Worker initialization timed out')
                elif w['ready'] and w['task'] is None and (stopping or not pending or len(workers)>limit):
                    retire(pid)
            if not stopping and pending:
                # Start at most one new process per loop; warming contexts remain bounded.
                if len(workers)<min(limit,len(pending)+sum(w['task'] is not None for w in workers.values())):
                    inbox=ctx.Queue(maxsize=1)
                    p=ctx.Process(target=_worker,args=(inbox,outbox,initializer,handler,arguments,parent.pid,parent.create_time()),daemon=True)
                    p.start();workers[p.pid]=dict(process=p,inbox=inbox,task=None,ready=False,started=now)
                    event('worker_start',worker_pid=p.pid)
                for w in workers.values():
                    if w['ready'] and w['task'] is None and pending and sum(v['task'] is not None for v in workers.values())<limit:
                        task=pending.popleft();w['task']=task;w['started']=now;w['inbox'].put(task)
            if not workers:
                if stopping:raise ExportStopped('Stopped after completing active cameras')
                if not pending:break
            if time.monotonic()-last_emit>EXECUTION_RUN_TIME_MONOTONIC_LAST_EMIT_THRESHOLD:event('heartbeat');last_emit=time.monotonic()
            try:kind,pid,key,payload=outbox.get(timeout=EXECUTION_DEFAULT_TIMEOUT_2)
            except queue.Empty:continue
            if pid not in workers:continue
            w=workers[pid]
            if kind=='ready':w['ready']=True;w['started']=time.monotonic();event('worker_ready',worker_pid=pid,**payload)
            elif kind=='init_error':
                retire(pid,True);initialization_failures+=1;limit=max(1,limit//2);last_adjust=time.monotonic()
                event('initialization_error',error=payload)
                if initialization_failures>options.retries:raise RuntimeError(payload)
            elif kind=='error':
                task=w['task'];retire(pid,True);failed(task,payload)
            elif kind=='done':
                if w['task'] is None or w['task'][0]!=key or key in done:raise RuntimeError('Unexpected worker completion')
                on_result(key,payload['value']);done.add(key);since_adjust+=1
                w['task']=None;w['started']=time.monotonic()
                detail={k:payload['value'][k] for k in ('resumed','renderer') if k in payload['value']} if isinstance(payload['value'],dict) else {}
                event('camera_complete',camera=key,seconds=payload['seconds'],**detail)
        if stopping:raise ExportStopped('Stopped after completing active cameras')
        assert len(done)==len(tasks)
    finally:
        for pid in list(workers):retire(pid,True)
        outbox.close();outbox.cancel_join_thread()
