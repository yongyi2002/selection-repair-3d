"""GT-free candidate policies; selected policy is explicitly opt-in."""
import numpy as np


def keep_non_enclosing(boxes,containment=.9,area_ratio=.5):
    boxes=np.asarray(boxes,float).reshape(-1,4);keep=np.ones(len(boxes),bool)
    area=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(1)
    for i in range(len(boxes)):
        for j in range(len(boxes)):
            if i==j or area[j]<=0 or area[j]>area_ratio*area[i]:continue
            intersection=np.maximum(np.minimum(boxes[i,2:],boxes[j,2:])-np.maximum(boxes[i,:2],boxes[j,:2]),0).prod()
            if intersection/area[j]>=containment:keep[i]=False
    return keep


def candidate_maps(probabilities,quality,box):
    probabilities=np.asarray(probabilities);h,w=probabilities.shape[1:]
    yy,xx=np.mgrid[:h,:w];inside=(xx+.5>=box[0])&(xx+.5<=box[2])&(yy+.5>=box[1])&(yy+.5<=box[3])
    masks=probabilities>.5;spill=(masks&~inside).sum((1,2))/np.maximum(masks.sum((1,2)),1)
    primary=int(np.argmax(quality));consistent=int(np.argmax(np.asarray(quality)-.5*spill))
    return {'quality':probabilities[primary],'consistent':probabilities[consistent],'clipped':probabilities[primary]*inside}, {'quality':primary,'consistent':consistent,'spill':spill.tolist(),'quality_scores':np.asarray(quality).tolist()}
