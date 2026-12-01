"""Python API for the same processing and export jobs used by the viewer."""
from pathlib import Path
import time
from .runtime import bootstrap

DEFAULT_PROCESSING=dict(source='originals',classId=1,originalClass=0,targets='all',quality=True,
    datasetVariant='C',projectionOnly=True,completeMetrics=True,spatial='audit',resources='auto',
    groupingMode='human',boundaryUncertaintyPx=2.)


def empty_workspace(class_id=1, class_name='Damage'):
    """Create a headless workspace that also meets the viewer's class schema."""
    return dict(schema='labell3d.project.v1', version='0.9.5', labels=[], cameras=[],
                classes=[dict(id=class_id, name=class_name, color='#d65b56')],
                settings=dict(units='m'))


class Job:
    def __init__(self,state,identifier):
        self._state=state;self.id=identifier;self.folder=state.project.root/'jobs'/identifier

    def status(self):
        from project import read_json
        return read_json(self.folder/'status.json')

    def wait(self,progress=None):
        from project import read_json
        previous=None
        try:
            while self._state.process and self._state.process.poll() is None:
                value=self._state.status()
                if progress and value!=previous:progress(value)
                previous=value;time.sleep(.5)
        except KeyboardInterrupt:
            self.cancel();raise
        value=self.status()
        if value.get('status')!='complete':raise RuntimeError(value.get('error',value.get('stage','Job did not complete')))
        return read_json(self.folder/'result.json')

    def cancel(self):
        self._state.cancel()


def create_project(folder,assets,name='Bridge'):
    bootstrap()
    from project import Project
    return Project.create(folder,assets,name)


def open_project(folder):
    bootstrap()
    from project import Project
    return Project(folder)


def _state(project):
    bootstrap()
    from project import Project
    from server import State
    state=State();state.project=project if isinstance(project,Project) else Project(project)
    return state


def process(project,options=None,workspace=None):
    """Start a browser-free dense run; return a Job with wait/status/cancel."""
    state=_state(project);options={**DEFAULT_PROCESSING,**(options or {})}
    options.setdefault('bridgeId',state.project.data['name'])
    workspace=workspace or state.project.workspace() or empty_workspace(options['classId'])
    value=state.start(options,workspace)
    return Job(state,value['job'])


def predict(config=None, progress=None):
    """Run the native semantic predictor in its configured inference environment."""
    from .prediction import run_prediction
    return run_prediction(config, progress=progress)


def export_dataset(project,processing_job,options=None):
    """Start the clean A/B/C exporter with the viewer dialog's defaults."""
    state=_state(project)
    value=state.export(processing_job,dict(options or {},exportDialog=True,queue=False))
    return Job(state,value['job'])


def resume(project,identifier):
    state=_state(project);value=state.launch(state.job(identifier))
    return Job(state,value['job'])
