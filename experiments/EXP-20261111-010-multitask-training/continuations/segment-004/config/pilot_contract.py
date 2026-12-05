"""Whole-document canonical-chat.v1 invariants, shared by CPU and GPU checks."""
import hashlib
from host_finetune.llama_chat_format import training_text_from_row, unsloth_response_markers

def canonical(tokenizer, row, capacity=16384):
    text = training_text_from_row(tokenizer, row['instruction'], row.get('input',''), row['output'])
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    header = tokenizer.encode(unsloth_response_markers(tokenizer)[1], add_special_tokens=False)
    positions = [i+len(header) for i in range(len(ids)-len(header)+1) if ids[i:i+len(header)] == header]
    assert len(positions) == 1
    start = positions[0]
    assert len(ids) <= capacity, 'refuse target truncation'
    assert ids[0] == tokenizer.bos_token_id and ids.count(tokenizer.bos_token_id) == 1
    assert ids[-1] == tokenizer.convert_tokens_to_ids('<|eot_id|>')
    assert tokenizer.decode(ids[start:-1],skip_special_tokens=False,clean_up_tokenization_spaces=False) == row['output'].strip()
    labels = [-100]*start + ids[start:]
    return dict(input_ids=ids,labels=labels,start=start,supervised=len(ids)-start,
                id=row.get('document_id'),body_sha256=hashlib.sha256(row['output'].encode()).hexdigest())

def verify(batch, expected):
    ids = batch['input_ids'][0].detach().cpu().tolist()
    labels = batch['labels'][0].detach().cpu().tolist()
    mask = batch.get('attention_mask')
    if mask is not None:
        mask = mask[0].detach().cpu().tolist()
        assert mask == [1]*len(expected['input_ids'])+[0]*(len(ids)-len(expected['input_ids']))
    n = len(expected['input_ids'])
    assert ids[:n] == expected['input_ids'] and labels[:n] == expected['labels']
    assert all(v == -100 for v in labels[n:])
    assert labels[expected['start']-1] == -100 and labels[expected['start']] == ids[expected['start']]
    assert labels[n-1] == ids[n-1]
    return dict(document_id=expected['id'],sequence_tokens=n,supervised_tokens=expected['supervised'],
                input_ids_sha256=hashlib.sha256(str(ids[:n]).encode()).hexdigest(),
                labels_sha256=hashlib.sha256(str(labels[:n]).encode()).hexdigest(),
                device=str(batch['input_ids'].device))
