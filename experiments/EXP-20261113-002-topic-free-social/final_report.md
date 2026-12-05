# Topic-free social instructions

Training reached step 250. The verified adapter is `adapter/checkpoint-250`, sha256 `b988e7fca948b765f04dc7ff80a767f0ca0b32baa56325ff7f3fbb6eb35237b2`. The best copy is the same file. Recovery checkpoints 200, 225, and 250 remain. Token-mean checkpoint 250 was not modified.

The optimizer finished all 4,000 visits and all 2,986,457 supervised tokens. The process then raised `NameError` while writing one summary field. That line did not change the checkpoint. Loss reduction was token-mean.

## What changed

Only the 700 X instructions and 300 LinkedIn instructions changed. X is now `Write an X post in the style of Jason Lemkin.` LinkedIn is now `Write a LinkedIn post in the style of Jason Lemkin.` Every assistant target stayed byte-identical, including the 1,719 long blog outputs and their endings. Supervised-token counts on the social rows did not change. Prompt sequences shortened by 4,200 tokens on X and 1,800 on LinkedIn.

## Training

Step time was 3,911 seconds, about 764 supervised tokens per second. Token-mean validation loss was 3.589, 2.929, 2.837, 2.785, 2.766, and 2.766 at steps 0, 50, 100, 150, 200, and 250. The control at steps 50 through 250 was 2.880, 2.778, 2.722, 2.707, and 2.704. Validation loss is not the decision.

Peak GPU use was 11,796 MiB of 16,303 MiB. Available RAM later fell to about 0.13 GiB. The monitor process stopped at step 140 after reading an empty heartbeat file. The training process kept going and was watched until it exited. No second worker was started.

## October comparison

The new adapter was generated on the frozen EXP-20261112-001 suite. Checkpoint 250 outputs were reused. Writing quality was not scored. X and LinkedIn are one prompt each. Copy failures stayed at zero. Differences are the new adapter minus checkpoint 250.

| | Articles, n=6 | Openings, n=6 |
|---|---:|---:|
| Style distance | −0.053, interval excludes zero, closer | −0.090, interval includes zero |
| Perspective distance | −0.028, interval includes zero | +0.104, interval includes zero |
| Task adherence | +0.065, interval excludes zero | −0.133, interval excludes zero |
| Words | −26, interval includes zero | −4, interval includes zero |
| Completion | 2/6, was 3/6 | 5/6, unchanged |
| Early stop | 0/6, unchanged | 0/6, unchanged |

Article length-limit stops rose from 3/6 to 4/6. Early stops did not return.

The one X post was 47 words against 52. Style moved 0.13 farther and perspective 0.51 farther. It did not open with the EchoSign anecdote. The one LinkedIn post was 182 words against 185 and still opened with “So I had my first CEO job, at Adobe Sign.” Style moved 0.08 farther and perspective 0.53 farther.

## Topic diagnostic

Twelve frozen prompts, six X and six LinkedIn, were generated for both adapters. This is not an October score.

The new adapter stayed on the supplied topic for annual-versus-monthly billing, the first sales hire, unpredictable usage pricing, a founder answering tickets, a public-company VP of sales, and product-qualified leads versus demo requests. It missed or only partly followed the flat-ARR Series A prompt, the second-product prompt, the cofounder split, and the seven-figure-logo prompt. Checkpoint 250 showed the same pattern of hits and misses, including the same off-topic seven-figure-logo story. LinkedIn outputs from both adapters still use the EchoSign “So I had” opening on several prompts.

## Decision

Retain the original token-mean adapter. Topic-free social training did not remove the stock LinkedIn anecdote, and the single generic X and LinkedIn prompts moved farther from the author. The model can still follow several specific topics, so that ability was not lost. Article style moved closer and early stops stayed at zero, but opening task adherence got worse and article completion fell. That is not a reason to replace checkpoint 250.
