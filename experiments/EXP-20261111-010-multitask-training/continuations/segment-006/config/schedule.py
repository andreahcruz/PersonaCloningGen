"""CPU check for the restored checkpoint interval. No model and no GPU."""
import json
from pathlib import Path

START = 100
END = 250
SAVE_STEPS = 25
EVAL_STEPS = 50
RESTORED = Path(__file__).resolve().parents[2] / 'segment-003/adapter/checkpoint-100/trainer_state.json'


def due(step, save_steps, eval_steps):
    save = step % save_steps == 0
    evaluate = step % eval_steps == 0
    return save, evaluate


def schedule(save_steps, eval_steps, start=START, end=END):
    saves, evals = [], []
    for step in range(start + 1, end + 1):
        save, evaluate = due(step, save_steps, eval_steps)
        if save:
            saves.append(step)
        if evaluate:
            evals.append(step)
    return saves, evals


def main():
    state = json.loads(RESTORED.read_text(encoding='utf-8'))
    restored_saves, restored_evals = schedule(state['save_steps'], state['eval_steps'])
    corrected_saves, corrected_evals = schedule(SAVE_STEPS, EVAL_STEPS)
    expected_saves = [125, 150, 175, 200, 225, 250]
    expected_evals = [150, 200, 250]
    assert state['save_steps'] == 50 and state['global_step'] == 100 and state['max_steps'] == 250
    assert restored_saves == [150, 200, 250], restored_saves
    assert 125 not in restored_saves and 175 not in restored_saves and 225 not in restored_saves
    assert corrected_saves == expected_saves, corrected_saves
    assert corrected_evals == expected_evals, corrected_evals
    result = {
        'status': 'PASS',
        'device': 'cpu',
        'model_loaded': False,
        'restored_trainer_state_save_steps': state['save_steps'],
        'restored_schedule_would_save': restored_saves,
        'effective_save_steps': SAVE_STEPS,
        'effective_eval_steps': EVAL_STEPS,
        'recovery_checkpoints': corrected_saves,
        'validation_steps': corrected_evals,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
