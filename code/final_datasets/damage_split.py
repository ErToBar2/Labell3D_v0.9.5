"""Native-pixel blackout of foreign-split damage only, with a 200 px margin."""
import cv2
import numpy as np

POLICY=dict(revision='foreign-damage-margin-200px.v1',margin_pixels=200,
    distance='Euclidean in original sensor pixels',scope='visible foreign-split damage masks and authored labels',
    whole_foreign_mesh_blackout=False)


def foreign_guard(observations,plan,role,shape,margin=POLICY['margin_pixels']):
    foreign=np.zeros(shape,bool);groups=set()
    for item in observations:
        owner=plan['groups'].get(item.group)
        if owner is None:raise ValueError('Damage has no frozen split owner: '+item.group)
        if owner['role']==role:continue
        groups.add(item.group);h,w=item.values.shape
        foreign[item.y:item.y+h,item.x:item.x+w]|=item.values
    forbidden=np.zeros(shape,bool)
    yy,xx=np.where(foreign)
    if len(xx):
        x0=max(0,int(xx.min())-margin);x1=min(shape[1],int(xx.max())+margin+1)
        y0=max(0,int(yy.min())-margin);y1=min(shape[0],int(yy.max())+margin+1)
        distance=cv2.distanceTransform((~foreign[y0:y1,x0:x1]).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        forbidden[y0:y1,x0:x1]=distance<=float(margin)
    return forbidden,dict(policy=POLICY,foreign_groups=sorted(groups),foreign_damage_pixels=int(foreign.sum()),
        forbidden_pixels=int(forbidden.sum()))
