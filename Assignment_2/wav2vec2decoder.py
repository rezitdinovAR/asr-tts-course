import math
from typing import List, Tuple
from collections import defaultdict

import kenlm
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import numpy as np


# ---------------------------------------------------------------------------
# Provided utility — do NOT modify
# ---------------------------------------------------------------------------

def _log_add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == float('-inf'):
        return b
    if b == float('-inf'):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class Wav2Vec2Decoder:
    def __init__(
            self,
            model_name="facebook/wav2vec2-base-100h",
            lm_model_path="lm/3-gram.pruned.1e-7.arpa.gz",
            beam_width=3,
            alpha=1.0,
            beta=1.0,
            temperature=1.0,
        ):
        """
        Args:
            model_name (str): Pretrained Wav2Vec2 model from HuggingFace.
            lm_model_path (str): Path to a KenLM .arpa/.arpa.gz model.
                Pass None to disable LM (Tasks 1–3).
            beam_width (int): Number of hypotheses kept during beam search.
            alpha (float): LM weight used in shallow fusion and rescoring.
                score = log_p_acoustic + alpha * log_p_lm + beta * num_words
            beta (float): Word insertion bonus (see above).
            temperature (float): Scales acoustic logits before softmax.
                T < 1 sharpens the distribution (model more confident).
                T > 1 flattens it (model less confident, giving LM more
                influence). T = 1.0 leaves logits unchanged.
        """
        # Interact with processor/model ONLY here and in decode() to obtain
        # logits — no further model calls are allowed anywhere else.
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name)

        self.vocab = {i: c for c, i in self.processor.tokenizer.get_vocab().items()}
        self.blank_token_id = self.processor.tokenizer.pad_token_id
        self.word_delimiter = self.processor.tokenizer.word_delimiter_token
        self.beam_width = beam_width
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature
        self.lm_model = kenlm.Model(lm_model_path) if lm_model_path else None

    # -----------------------------------------------------------------------
    # Provided utility — do NOT modify
    # -----------------------------------------------------------------------

    def _ids_to_text(self, token_ids: List[int]) -> str:
        """Convert a list of token IDs to a decoded string."""
        text = ''.join(self.vocab[i] for i in token_ids)
        return text.replace(self.word_delimiter, ' ').strip().lower()

    # -----------------------------------------------------------------------
    # Tasks 1–4: implement the methods below
    # -----------------------------------------------------------------------

    def greedy_decode(self, logits: torch.Tensor) -> str:
        """
        Perform greedy decoding (find best CTC path).

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V).

        Returns:
            str: Decoded transcript.
        """
        if not isinstance(logits, np.ndarray):
            logits = logits.detach().cpu().numpy()

        single = logits.ndim == 2
        if single:
            logits = logits[np.newaxis, ...]

        id_to_token     = self.processor.tokenizer.decoder
        blank_id        = self.processor.tokenizer.pad_token_id
        word_delimiter  = self.processor.tokenizer.word_delimiter_token

        results = []
        for b in range(logits.shape[0]):
            pred_ids = np.argmax(logits[b], axis=-1)

            collapsed = []
            prev = -1
            for tid in pred_ids:
                tid = int(tid)
                if tid != prev:
                    collapsed.append(tid)
                prev = tid

            filtered = [tid for tid in collapsed if tid != blank_id]

            chars = [id_to_token.get(tid, '') for tid in filtered]

            text = ''.join(chars)
            if word_delimiter:
                text = text.replace(word_delimiter, ' ')

            results.append(text.strip().lower())

        return results[0] if single else results

    def beam_search_decode(self, logits: torch.Tensor, return_beams: bool = False):
        """
        Perform beam search decoding (no LM).

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V), where
                T - number of time steps and
                V - vocabulary size.
            return_beams (bool): Return all beam hypotheses for second-pass
                LM rescoring.

        Returns:
            Union[str, List[Tuple[List[int], float]]]:
                str - best decoded transcript (if return_beams=False).
                List[Tuple[List[int], float]] - list of (token_ids, log_prob)
                    tuples sorted best-first (if return_beams=True).
        """
        if not isinstance(logits, np.ndarray):
          logits = logits.detach().cpu().numpy()

        max_logits = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - max_logits
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

        T, V = log_probs.shape
        NEG_INF = float('-inf')

        beams = {(): (0.0, NEG_INF)}

        for t in range(T):
            new_beams = defaultdict(lambda: (NEG_INF, NEG_INF))

            for prefix, (p_b, p_nb) in beams.items():
                p_total = np.logaddexp(p_b, p_nb)

                for c in range(V):
                    p_c = log_probs[t, c]

                    if c == self.blank_token_id:
                        old_b, old_nb = new_beams[prefix]
                        new_beams[prefix] = (
                            np.logaddexp(old_b, p_total + p_c),
                            old_nb,
                        )

                    elif len(prefix) > 0 and c == prefix[-1]:
                        new_prefix = prefix + (c,)
                        old_b, old_nb = new_beams[new_prefix]
                        new_beams[new_prefix] = (
                            old_b,
                            np.logaddexp(old_nb, p_b + p_c),
                        )
                        old_b, old_nb = new_beams[prefix]
                        new_beams[prefix] = (
                            old_b,
                            np.logaddexp(old_nb, p_nb + p_c),
                        )

                    else:
                        new_prefix = prefix + (c,)
                        old_b, old_nb = new_beams[new_prefix]
                        new_beams[new_prefix] = (
                            old_b,
                            np.logaddexp(old_nb, p_total + p_c),
                        )

            sorted_beams = sorted(
                new_beams.items(),
                key=lambda x: np.logaddexp(x[1][0], x[1][1]),
                reverse=True,
            )[:self.beam_width]

            beams = dict(sorted_beams)

        results = []
        for prefix, (p_b, p_nb) in beams.items():
            score = float(np.logaddexp(p_b, p_nb))
            results.append((list(prefix), score))

        results.sort(key=lambda x: x[1], reverse=True)

        if return_beams:
            return results

        return self._ids_to_text(results[0][0])
    
    def beam_search_with_lm(self, logits: torch.Tensor) -> str:
        """
        Perform beam search decoding with shallow LM fusion.

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V), where
                T - number of time steps and
                V - vocabulary size.

        Returns:
            str: Decoded transcript.
        """
        if not self.lm_model:
            raise ValueError("KenLM model required for LM shallow fusion")
        if not isinstance(logits, np.ndarray):
            logits = logits.detach().cpu().numpy()

        max_val = np.max(logits, axis=-1, keepdims=True)
        shifted = logits - max_val
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

        T, V = log_probs.shape
        NEG_INF = float('-inf')

        word_delim_id = None
        for tid, ch in self.vocab.items():
            if ch == self.word_delimiter:
                word_delim_id = tid
                break

        def _lm_score(prefix, eos=False):
            """Return (lm_log_prob_natural, num_words) for a prefix.

            During search (eos=False): score only *complete* words —
            i.e. exclude the last word if prefix doesn't end with |.
            At final ranking (eos=True): score ALL words including the
            last (possibly partial) one, and add </s> context.
            """
            if not prefix:
                return 0.0, 0

            text = self._ids_to_text(list(prefix))
            words = text.split()

            if not eos and word_delim_id is not None:
                if prefix[-1] != word_delim_id:
                    words = words[:-1]

            n_words = len(words)
            if n_words == 0:
                return 0.0, 0

            sentence = ' '.join(words)
            score_log10 = self.lm_model.score(sentence, bos=True, eos=eos)
            return score_log10 * math.log(10), n_words   # log10 → ln

        def _combined(prefix, p_b, p_nb, eos=False):
            acoustic = _log_add(p_b, p_nb)
            lm, nw = _lm_score(prefix, eos=eos)
            return acoustic + self.alpha * lm + self.beta * nw

        beams = {(): (0.0, NEG_INF)}

        for t in range(T):
            new_beams = defaultdict(lambda: (NEG_INF, NEG_INF))

            for prefix, (p_b, p_nb) in beams.items():
                p_total = _log_add(p_b, p_nb)

                for c in range(V):
                    lp = log_probs[t, c]

                    if c == self.blank_token_id:
                        ob, onb = new_beams[prefix]
                        new_beams[prefix] = (_log_add(ob, p_total + lp), onb)

                    elif prefix and c == prefix[-1]:
                        ext = prefix + (c,)
                        ob, onb = new_beams[ext]
                        new_beams[ext] = (ob, _log_add(onb, p_b + lp))
                        ob, onb = new_beams[prefix]
                        new_beams[prefix] = (ob, _log_add(onb, p_nb + lp))

                    else:
                        ext = prefix + (c,)
                        ob, onb = new_beams[ext]
                        new_beams[ext] = (ob, _log_add(onb, p_total + lp))

            scored = []
            for pf, (pb, pnb) in new_beams.items():
                scored.append((pf, (pb, pnb), _combined(pf, pb, pnb)))

            scored.sort(key=lambda x: x[2], reverse=True)
            beams = {s[0]: s[1] for s in scored[:self.beam_width]}

        final = []
        for prefix, (p_b, p_nb) in beams.items():
            s = _combined(prefix, p_b, p_nb, eos=True)
            final.append((prefix, s))

        final.sort(key=lambda x: x[1], reverse=True)
        return self._ids_to_text(list(final[0][0]))

    def lm_rescore(self, beams: List[Tuple[List[int], float]]) -> str:
        """
        Perform second-pass LM rescoring on beam search outputs.

        Args:
            beams (List[Tuple[List[int], float]]): List of (token_ids, log_prob)
                tuples from beam_search_decode(logits, return_beams=True).

        Returns:
            str: Best rescored transcript.
        """
        if not self.lm_model:
            raise ValueError("KenLM model required for LM rescoring")
        # <YOUR CODE GOES HERE>
        raise NotImplementedError

    # -----------------------------------------------------------------------
    # Provided — do NOT modify
    # -----------------------------------------------------------------------

    def decode(self, audio_input: torch.Tensor, method: str = "greedy") -> str:
        """
        Run the full decoding pipeline on a raw audio tensor.

        Args:
            audio_input (torch.Tensor): 1-D or 2-D audio waveform at 16 kHz.
            method (str): One of "greedy", "beam", "beam_lm", "beam_lm_rescore".

        Returns:
            str: Decoded transcript (lowercase).
        """
        inputs = self.processor(audio_input, return_tensors="pt", sampling_rate=16000)
        with torch.no_grad():
            logits = self.model(inputs.input_values.squeeze(0)).logits[0]

        # Temperature scaling (Task 3): flatten/sharpen the distribution
        # before log_softmax.  T=1.0 is a no-op.  Your decoders must call
        # torch.log_softmax on the logits they receive — do not call it here.
        logits = logits / self.temperature

        if method == "greedy":
            return self.greedy_decode(logits)
        elif method == "beam":
            return self.beam_search_decode(logits)
        elif method == "beam_lm":
            return self.beam_search_with_lm(logits)
        elif method == "beam_lm_rescore":
            beams = self.beam_search_decode(logits, return_beams=True)
            return self.lm_rescore(beams)
        else:
            raise ValueError(
                f"Unknown method '{method}'. "
                "Choose one of: 'greedy', 'beam', 'beam_lm', 'beam_lm_rescore'."
            )


# ---------------------------------------------------------------------------
# Quick debug helper — run this file directly to sanity-check your decoder
# on the provided examples/ clips before evaluating on the full test sets.
# ---------------------------------------------------------------------------

def test(decoder: Wav2Vec2Decoder, audio_path: str, reference: str) -> None:
    import jiwer

    audio_input, sr = torchaudio.load(audio_path)
    assert sr == 16000, f"Expected 16 kHz, got {sr} Hz for {audio_path}"

    print("=" * 60)
    print(f"REF : {reference}")

    for method in ["greedy", "beam", "beam_lm", "beam_lm_rescore"]:
        try:
            hyp = decoder.decode(audio_input, method=method)
        except NotImplementedError:
            print(f"  [{method}] not yet implemented")
            continue
        except ValueError as e:
            print(f"  [{method}] skipped ({e})")
            continue
        cer = jiwer.cer(reference, hyp)
        wer = jiwer.wer(reference, hyp)
        print(f"  [{method}] {hyp}")
        print(f"           WER={wer:.2%}  CER={cer:.2%}")


if __name__ == "__main__":
    # Reference transcripts are lowercase to match the evaluation manifests.
    # examples/ clips are for quick debugging only — use data/librispeech_test_other/
    # and data/earnings22_test/ for all reported metrics.
    test_samples = [
        ("examples/sample1.wav", "if you are generous here is a fitting opportunity for the exercise of your magnanimity if you are proud here am i your rival ready to acknowledge myself your debtor for an act of the most noble forbearance"),
        ("examples/sample2.wav", "and if any of the other cops had private rackets of their own izzy was undoubtedly the man to find it out and use the information with a beat such as that even going halves and with all the graft to the upper brackets he'd still be able to make his pile in a matter of months"),
        ("examples/sample3.wav", "guess a man gets used to anything hell maybe i can hire some bums to sit around and whoop it up when the ships come in and bill this as a real old martian den of sin"),
        ("examples/sample4.wav", "it was a tune they had all heard hundreds of times so there was no difficulty in turning out a passable imitation of it to the improvised strains of i didn't want to do it the prisoner strode forth to freedom"),
        ("examples/sample5.wav", "marguerite tired out with this long confession threw herself back on the sofa and to stifle a slight cough put up her handkerchief to her lips and from that to her eyes"),
        ("examples/sample6.wav", "at this time all participants are in a listen only mode"),
        ("examples/sample7.wav", "the increase was mainly attributable to the net increase in the average size of our fleets"),
        ("examples/sample8.wav", "operating surplus is a non cap financial measure which is defined as fully in our press release"),
    ]

    decoder = Wav2Vec2Decoder(lm_model_path="./lm/3-gram.pruned.1e-7.arpa.gz")  # set lm_model_path for Tasks 4+

    for audio_path, reference in test_samples:
        test(decoder, audio_path, reference)
