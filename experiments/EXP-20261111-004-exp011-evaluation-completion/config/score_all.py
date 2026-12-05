"""One bounded Qwen residency for passing v2 channels; atomic skip on resume."""
from execution import E,V,PARENT,verify,read,obj
import judge_v2
from telemetry_v3 import phase

def main():
    verify();phase('before_judge')
    try:
        for category in sorted({c['category'] for c in read(PARENT/'config/suite.jsonl')}):
            judge_v2.suite(category)
            print('Completed scoring category '+category,flush=True)
        phase('after_judge')
    finally:
        try:judge_v2.api('/api/generate',{'model':'qwen2.5:14b','keep_alive':0})
        except OSError:pass
        phase('after_judge_unload')

if __name__=='__main__':main()
