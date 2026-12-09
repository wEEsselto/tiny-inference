"""
Export the SentencePiece tokenizer (tokenizer.model) to tiny-inference's tok.bin.

Usage:
    python tools/export_tok.py                         # models/tokenizer.model -> models/tok.bin
    python tools/export_tok.py IN.model OUT.bin

File format v1 (all little-endian)
----------------------------------
Header:
  char[4]  magic "TTOK"
  int32    version (= 1)
  int32    vocab_size
  int32    max_token_length   (longest piece in bytes)
Then, for each token id 0 .. vocab_size-1:
  float32  score              (BPE merge priority: higher merges first)
  int32    length             (bytes)
  bytes    piece              (UTF-8, no terminating 0)

Pieces are stored as SentencePiece has them, except that the word-start marker
"▁" is replaced by a plain space. Byte-fallback tokens stay literal ("<0x0A>").
"""

import argparse
import struct

import sentencepiece as spm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", default="models/tokenizer.model")
    p.add_argument("out", nargs="?", default="models/tok.bin")
    a = p.parse_args()

    sp = spm.SentencePieceProcessor(model_file=a.model)
    n = sp.vocab_size()

    pieces, scores = [], []
    for i in range(n):
        pieces.append(sp.id_to_piece(i).replace("▁", " ").encode("utf-8"))
        scores.append(sp.get_score(i))
    max_len = max(len(b) for b in pieces)

    with open(a.out, "wb") as f:
        f.write(struct.pack("<4s3i", b"TTOK", 1, n, max_len))
        for b, s in zip(pieces, scores):
            f.write(struct.pack("<fi", s, len(b)))
            f.write(b)

    print(f"OK: {n} tokens, max length {max_len} bytes -> {a.out}")


if __name__ == "__main__":
    main()
