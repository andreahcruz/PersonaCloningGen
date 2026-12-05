# STYLE reward probe

This is not an ASTRAPOP training run. The local paper describes paraphrase SFT followed by PPO, DPO, or CPO with an authorship reward and LoRA on query and value. That reward model is not in this repository. The probe instead uses cosine similarity to the five-excerpt Lemkin STYLE vector.

On 16 train sentences, mean cosine is 0.241 for the authentic sentence, −0.092 for its PEGASUS paraphrase, −0.139 for a blank, 0.167 for punctuation, 0.105 for the word "really" repeated, and 0.376 for the first three words of the authentic sentence. Copying the paraphrase scores −0.092.

The reward prefers an artificially shortened fragment over the full authentic sentence, and it also ranks punctuation above the paraphrases. No policy optimization was run on it. Ordinary DPO was not relabeled ASTRAPOP.
