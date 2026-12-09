"""Grounded-SAM adapters. Candidate selection uses model scores, never GT."""
import numpy as np
import torch
from scipy.special import expit
from PIL import Image
from .text_candidates import keep_non_enclosing
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
from segment_anything import sam_model_registry,SamPredictor


class GroundedSAM:
    def __init__(self,detector_path,sam_path,device='cpu',threshold=.25,sam_type='vit_b',detector_id='IDEA-Research/grounding-dino-tiny',detector_revision=None):
        self.device=device;self.threshold=threshold
        self.model_info={'detector':detector_id,'detector_revision':detector_revision,'sam':sam_type}
        if sam_type not in ('vit_b','vit_l','vit_h'): raise ValueError('Unsupported SAM type')
        if not 0 < threshold < 1: raise ValueError('Threshold must be in (0, 1)')
        self.processor=AutoProcessor.from_pretrained(detector_path,local_files_only=True,use_fast=True)
        self.detector=AutoModelForZeroShotObjectDetection.from_pretrained(detector_path,local_files_only=True).to(device).eval()
        sam=sam_model_registry[sam_type](checkpoint=str(sam_path)).to(device).eval()
        self.sam=SamPredictor(sam)

    def set_image(self,rgb):
        self.rgb=np.asarray(rgb,np.uint8)
        self.sam.set_image(self.rgb)

    def segment(self,box=None,clicks=None):
        logits,quality,_=self.sam.predict(box=box,point_coords=clicks,point_labels=None if clicks is None else np.ones(len(clicks),int),multimask_output=True,return_logits=True)
        selected=int(np.argmax(quality))
        return expit(logits[selected]),{'quality_scores':quality.tolist(),'selected':selected}

    def text(self,text,category=None,policy="original__all__quality"):
        if policy not in ("original__all__quality","context__non_enclosing__quality"):
            raise ValueError("Unknown text policy: "+policy)
        if policy == "context__non_enclosing__quality":
            if not category: raise ValueError("Context policy requires object category")
            text=text.rstrip(". ")+" of the "+category.lower()+"."
        image=Image.fromarray(self.rgb)
        inputs=self.processor(images=image,text=text,return_tensors='pt').to(self.device)
        with torch.inference_mode(): output=self.detector(**inputs)
        result=self.processor.post_process_grounded_object_detection(output,input_ids=inputs['input_ids'],threshold=self.threshold,text_threshold=self.threshold,target_sizes=[(image.height,image.width)])[0]
        boxes=result['boxes'].detach().cpu().numpy();scores=result['scores'].detach().cpu().numpy()
        probability=np.zeros(self.rgb.shape[:2],np.float32);records=[]
        keep=keep_non_enclosing(boxes) if policy == "context__non_enclosing__quality" else np.ones(len(boxes),bool)
        for bi,(box,score) in enumerate(zip(boxes,scores)):
            if not keep[bi]:
                records.append({"box":box.tolist(),"score":float(score),"retained_non_enclosing":False})
                continue
            prob,record=self.segment(box=box)
            probability=np.maximum(probability,prob)
            records.append({'box':box.tolist(),'score':float(score),'retained_non_enclosing':True,**record})
        return probability,{'policy':policy,'text':text,'boxes':records,'detected':bool(len(boxes)),'box_threshold':self.threshold,'text_threshold':self.threshold,'fusion':'per_pixel_max over retained boxes','candidate_selection':'SAM predicted quality argmax, not GT'}


def text_prompt(rgb_views,part_name,detector,sam=None):
    maps=[];records=[]
    for vi,rgb in enumerate(rgb_views):
        detector.set_image(rgb);prob,record=detector.text(part_name);maps.append(prob);records.append({'view':vi,**record})
    return maps,[p>.5 for p in maps],records
