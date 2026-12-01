"""Exact pixel-cell boundaries as vector rings, including holes; no simplification."""
import numpy as np

# Module parameters. Explicit configuration overrides take precedence.
MASK_VECTORS_RINGS_LEN_CLEAN_THRESHOLD = 4


def rings(mask):
 a=np.asarray(mask,dtype=bool)
 if not a.any():return []
 # Trace only occupied bounds; scanning full 20 MP images four more times per
 # layer dominated group switching. Coordinates and pixel-cell edges are exact.
 ys=np.flatnonzero(a.any(axis=1));xs=np.flatnonzero(a.any(axis=0))
 x0,x1,y0,y1=int(xs[0]),int(xs[-1])+1,int(ys[0]),int(ys[-1])+1
 if (y1-y0,x1-x0)!=a.shape:
  return [[[x+x0,y+y0] for x,y in loop] for loop in rings(a[y0:y1,x0:x1])]
 edges={}
 def add(start,end,direction):edges.setdefault(start,[]).append((end,direction))
 def runs(values):
  padded=np.pad(values.astype(np.int8),((0,0),(1,1)))
  ys,xs=np.where(np.diff(padded,axis=1)!=0)
  for i in range(0,len(xs),2):yield int(ys[i]),int(xs[i]),int(xs[i+1])
 top=a & ~np.pad(a[:-1],((1,0),(0,0)))
 bottom=a & ~np.pad(a[1:],((0,1),(0,0)))
 left=a & ~np.pad(a[:,:-1],((0,0),(1,0)))
 right=a & ~np.pad(a[:,1:],((0,0),(0,1)))
 for y,x0,x1 in runs(top):add((x0,y),(x1,y),0)
 for y,x0,x1 in runs(bottom):add((x1,y+1),(x0,y+1),2)
 for x,y0,y1 in runs(left.T):add((x,y1),(x,y0),3)
 for x,y0,y1 in runs(right.T):add((x+1,y0),(x+1,y1),1)
 # Split segments at junctions (diagonally touching components share a corner).
 vertices=set(edges)
 by_x={};by_y={}
 for x,y in vertices:by_x.setdefault(x,[]).append(y);by_y.setdefault(y,[]).append(x)
 for v in by_x.values():v.sort()
 for v in by_y.values():v.sort()
 import bisect
 split={}
 for start,values in edges.items():
  for end,d in values:
   axis=0 if d%2==0 else 1;line=by_y[start[1]] if axis==0 else by_x[start[0]]
   lo,hi=sorted((start[axis],end[axis]));inside=line[bisect.bisect_right(line,lo):bisect.bisect_left(line,hi)]
   if end[axis]<start[axis]:inside=inside[::-1]
   pts=[start]+[(v,start[1]) if axis==0 else (start[0],v) for v in inside]+[end]
   for u,v in zip(pts,pts[1:]):split.setdefault(u,[]).append((v,d))
 edges=split;out=[]
 while edges:
  start=next(iter(edges));point=start;previous=None;loop=[]
  while True:
   loop.append(list(point));choices=edges[point]
   index=0 if previous is None else min(range(len(choices)),key=lambda i:{1:0,0:1,3:2,2:3}[(choices[i][1]-previous)%4])
   point,previous=choices.pop(index)
   if not choices:del edges[tuple(loop[-1])]
   if point==start:break
  # Remove collinear junctions but keep exact cell edges.
  clean=[p for i,p in enumerate(loop) if (p[0]-loop[i-1][0])*(loop[(i+1)%len(loop)][1]-p[1])!=(p[1]-loop[i-1][1])*(loop[(i+1)%len(loop)][0]-p[0])]
  if len(clean)>=MASK_VECTORS_RINGS_LEN_CLEAN_THRESHOLD:out.append(clean)
 return out

def vector_layers(mask):
 return {'foreground':rings(mask==1),'ignore':rings(mask==255),'foregroundPixels':int(np.count_nonzero(mask==1)),'ignorePixels':int(np.count_nonzero(mask==255)),'geometry':'Exact native pixel-cell boundaries; even-odd fill preserves holes.'}
