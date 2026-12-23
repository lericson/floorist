import torch

from .. import stats
from ..utils import divisible
from .embed import TOK_STOP, TOK_START, NUM_VERTICES_PER_SEGMENT, NUM_COORDS_PER_VERTEX


def top_p_logits(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    assert logits.dim() == 2  # [BATCH_SIZE, VOCAB_SIZE]

    assert 0 <= top_p <= 1.0

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)

    # cum_probs[..., i] is sum probability up to but excluding i.
    cum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    cum_probs[..., 1:] = cum_probs[..., :-1].clone()
    cum_probs[...,  0] = 0.0

    # Erase positions where sum probability up to then exceeds top_p.
    erase = top_p < cum_probs

    # Replace logits to be erased with -inf in the sorted_logits
    sorted_logits[erase] = -torch.inf

    # Reverse the sorting process by mapping back sorted_logits to their original position
    logits = torch.gather(sorted_logits, 1, sorted_indices.argsort(-1))

    return logits


@stats.measure_func
def sample(model, contexts, *, segment_sets=None, min_num_segments=1,
           max_num_segments=None, top_p=0.8, temp=None):

    device = contexts.image[0].device
    num_seqs = len(contexts.image)

    if segment_sets is None:
        shape = (num_seqs, 0, NUM_VERTICES_PER_SEGMENT, NUM_COORDS_PER_VERTEX)
        segment_sets = torch.empty(shape, device=device)

    if max_num_segments is None:
        max_num_segments = model.max_num_segments

    contexts_emb = model.encode_contexts(contexts)
    if hasattr(model.decoder, 'reset_cache'):
        model.decoder.reset_cache()
    del contexts

    seqs = model.target_segemb.sequences(segment_sets)

    # Cut off EOS token
    seqs = torch.stack([seq[:-1] for seq in seqs])

    while not torch.all(torch.any(seqs == TOK_STOP, dim=-1), dim=0):

        # Exclude start token
        num_verts = t = seqs[..., 1:].shape[-1]
        num_segs  = num_verts // NUM_VERTICES_PER_SEGMENT

        if max_num_segments <= num_segs:
            break

        tok_logits = model.logits(contexts_emb, seqs, start_at=t).float()

        next_tok_logits = tok_logits[..., -1, :]
        if temp is not None and temp != 1.0:
            next_tok_logits = next_tok_logits/temp
        if top_p is not None and top_p != 1.0:
            next_tok_logits = top_p_logits(next_tok_logits, top_p)
        next_tok_probs  = torch.softmax(next_tok_logits, dim=-1)

        is_seg_boundary = divisible(num_verts, NUM_VERTICES_PER_SEGMENT)

        # Can't ever generate an SOS token
        next_tok_probs[..., TOK_START] = 0.0

        if not is_seg_boundary or num_segs < min_num_segments:
            # Can't have an EOS token here
            next_tok_probs[..., TOK_STOP] = 0.0

        # Check if we just made an all-zero distribution, then force EOS.
        prob_mass = next_tok_probs.sum(dim=-1)
        near_zero = prob_mass < 1e-9
        next_tok_probs[near_zero, TOK_STOP] = 1.0

        if not torch.all(torch.isfinite(next_tok_probs)):
            raise ValueError(next_tok_probs)

        toks = torch.multinomial(next_tok_probs, 1, True)
        seqs = torch.concat((seqs, toks), dim=-1)

    # Set tokens after stop token to also be stop token.
    seqs[0 < torch.cumsum(seqs == TOK_STOP, dim=-1)] = TOK_STOP

    if not torch.all(seqs[..., -1] == TOK_STOP):
        seqs = torch.concat((seqs, seqs[..., -1:]), dim=-1)
        seqs[..., -1] = TOK_STOP

    return [model.target_segemb.decode(seq) for seq in seqs]
