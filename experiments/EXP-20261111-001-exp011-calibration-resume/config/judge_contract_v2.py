"""Same ordinal rubric and strict validator; repair schema and fact decision order."""
import json
from continuation import PARENT
from judge_contract import STYLE,QUALITY as OLD_QUALITY,FACTS as OLD_FACTS,validate,claims

QUALITY=OLD_QUALITY.split('Return exactly')[0]+'''Allowed ending values are EXACTLY natural_complete, opening_complete, incomplete, censored. Use censored only for a true cap_terminated flag. Return both A and B objects with the required keys; no extra keys. The following is a structurally valid illustration, not a score recommendation: {"A":{"coherence":3,"topic_relevance":3,"instruction_adherence":3,"ending":"natural_complete","observations":"illustrative explanation"},"B":{"coherence":3,"topic_relevance":3,"instruction_adherence":3,"ending":"incomplete","observations":"illustrative explanation"}}. Apply the supplied JSON schema and actual candidate flags instead of copying the example values.'''
FACTS=OLD_FACTS+''' Decide first whether the sentence asserts a checkable real-world event/state. An imperative such as "Talk to customers" is advice, not an event assertion: label not_applicable with evidence_ids=[]. "I think founders should talk to customers" is also advice/opinion, not evidence that any meeting occurred. "I met a customer last week" asserts an actual event: if supplied evidence neither supports nor contradicts it, label unverifiable with evidence_ids=[]. Do not demand a source for a recommendation, and do not invent evidence for an anecdote. Only explicit conflict supports contradicted.'''
SYSTEMS={'style':STYLE,'quality':QUALITY,'facts':FACTS}
ENDINGS=['natural_complete','opening_complete','incomplete','censored']

def object_schema(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}

def schema(component,payload):
    if component=='facts':
        ids=[x['id'] for x in payload['claims']];eids=[x['id'] for x in payload['evidence']]
        item=object_schema({'id':{'type':'string','enum':ids},'label':{'type':'string','enum':['supported','contradicted','unverifiable','not_applicable']},'evidence_ids':{'type':'array','items':{'type':'string','enum':eids}},'reason':{'type':'string'}})
        return object_schema({'claims':{'type':'array','items':item,'minItems':len(ids),'maxItems':len(ids)}})
    sides={}
    for side in ['A','B']:
        dims=['author_style'] if component=='style' else ['coherence','topic_relevance','instruction_adherence']
        props={d:{'type':'integer','minimum':1,'maximum':5} for d in dims}
        if component=='quality':props['ending']={'type':'string','enum':['censored'] if payload['candidates'][side]['cap_terminated'] else ENDINGS[:3]}
        props['observations']={'type':'string'};sides[side]=object_schema(props)
    return object_schema(sides)
