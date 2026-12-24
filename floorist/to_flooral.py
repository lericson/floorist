"""Convert Floorist weights to Flooral weights that compute the same function.

Floorist's decoder normalizes the feed-forward input with norm2, the same
layer norm as the cross-attention, and never uses norm3. Flooral uses norm3
there, so copying norm2 into norm3 gives a Flooral model with identical
outputs, which can then learn separate norms. Use the result with
--model=flooral_rztx (Floorist's decoder layer and vertex table).
"""

import argparse
import re

import torch


def floorist_to_flooral(state_dict: dict) -> dict:
    state_dict = dict(state_dict)
    for key in list(state_dict):
        if (m := re.fullmatch(r'(decoder\.layers\.\d+)\.norm2\.(weight|bias)', key)):
            state_dict[f'{m[1]}.norm3.{m[2]}'] = state_dict[key].clone()
    return state_dict


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('input',  help='Floorist model.pt')
    parser.add_argument('output', help='Flooral model.pt to write')
    ns = parser.parse_args(args)
    state_dict = torch.load(ns.input, map_location='cpu')
    torch.save(floorist_to_flooral(state_dict), ns.output)


if __name__ == "__main__":
    main()
