#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tokenizer.h"

static int compare_index(const void *a, const void *b) {
    return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

// id of an exact piece, or -1
static int lookup(const Tokenizer *t, const char *str) {
    TokenIndex key = { str, 0 };
    TokenIndex *hit = bsearch(&key, t->sorted, t->vocab_size, sizeof(TokenIndex), compare_index);
    return hit ? hit->id : -1;
}

int tokenizer_load(Tokenizer *t, const char *path) {
    memset(t, 0, sizeof(*t));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "tokenizer_load: cannot open %s\n", path); return -1; }

    char magic[4];
    int header[3];   // version, vocab_size, max_token_length
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "TTOK", 4) != 0 ||
        fread(header, sizeof(int), 3, f) != 3 || header[0] != 1) {
        fprintf(stderr, "tokenizer_load: %s is not a v1 tok.bin\n", path);
        fclose(f);
        return -1;
    }
    t->vocab_size       = header[1];
    t->max_token_length = header[2];
    t->pieces = calloc(t->vocab_size, sizeof(char *));
    t->scores = calloc(t->vocab_size, sizeof(float));
    t->sorted = calloc(t->vocab_size, sizeof(TokenIndex));
    if (!t->pieces || !t->scores || !t->sorted) goto fail;

    for (int i = 0; i < t->vocab_size; i++) {
        int len;
        if (fread(&t->scores[i], sizeof(float), 1, f) != 1 || fread(&len, sizeof(int), 1, f) != 1) goto fail;
        t->pieces[i] = malloc(len + 1);
        if (!t->pieces[i] || fread(t->pieces[i], 1, len, f) != (size_t)len) goto fail;
        t->pieces[i][len] = '\0';
        t->sorted[i] = (TokenIndex){ t->pieces[i], i };
    }
    fclose(f);

    qsort(t->sorted, t->vocab_size, sizeof(TokenIndex), compare_index);
    for (int b = 0; b < 256; b++) {
        t->byte_pieces[2 * b]     = (char)b;
        t->byte_pieces[2 * b + 1] = '\0';
    }
    return 0;

fail:   // one cleanup path for every read error
    fprintf(stderr, "tokenizer_load: %s is truncated or out of memory\n", path);
    fclose(f);
    tokenizer_free(t);
    return -1;
}

void tokenizer_free(Tokenizer *t) {
    if (t->pieces)
        for (int i = 0; i < t->vocab_size; i++) free(t->pieces[i]);
    free(t->pieces); free(t->scores); free(t->sorted);
    memset(t, 0, sizeof(*t));
}

int tokenizer_encode(const Tokenizer *t, const char *text, int add_bos, int *ids, int max_ids) {
    int n = 0;
    #define PUSH(id) do { if (n >= max_ids) return -1; ids[n++] = (id); } while (0)

    if (add_bos) PUSH(TOKEN_BOS);

    // SentencePiece adds a space in front of the text ("dummy prefix"),
    // so "Once" becomes " Once", the same piece as mid-sentence.
    if (text[0] != '\0') PUSH(lookup(t, " "));

    // 1. one token per UTF-8 character. A character is a start byte followed by
    //    continuation bytes (10xxxxxx). Unknown characters fall back to byte tokens.
    char buf[8];
    for (const char *c = text; *c != '\0'; ) {
        int len = 0;
        do { buf[len++] = *c++; }
        while (*c != '\0' && ((unsigned char)*c & 0xC0) == 0x80 && len < 4);
        buf[len] = '\0';

        int id = lookup(t, buf);
        if (id != -1) PUSH(id);
        else for (int i = 0; i < len; i++) PUSH((unsigned char)buf[i] + 3);   // <0x00> is id 3
    }

    // 2. BPE: repeatedly merge the adjacent pair whose merged piece has the best score,
    //    until no adjacent pair forms a known piece.
    char *pair = malloc(2 * t->max_token_length + 1);
    if (!pair) return -1;
    while (1) {
        float best_score = -1e10f;
        int best_id = -1, best_i = -1;
        for (int i = 0; i + 1 < n; i++) {
            snprintf(pair, 2 * t->max_token_length + 1, "%s%s", t->pieces[ids[i]], t->pieces[ids[i + 1]]);
            int id = lookup(t, pair);
            if (id != -1 && t->scores[id] > best_score) {
                best_score = t->scores[id];
                best_id = id;
                best_i = i;
            }
        }
        if (best_i == -1) break;

        ids[best_i] = best_id;                                   // merge pair into one token
        memmove(&ids[best_i + 1], &ids[best_i + 2], (n - best_i - 2) * sizeof(int));
        n--;
    }
    free(pair);
    return n;
    #undef PUSH
}

const char *tokenizer_decode(const Tokenizer *t, int prev, int token) {
    const char *piece = t->pieces[token];
    if (prev == TOKEN_BOS && piece[0] == ' ') piece++;   // undo the dummy prefix

    // byte tokens look like "<0x0A>": print the raw byte instead
    unsigned int byte;
    if (strlen(piece) == 6 && sscanf(piece, "<0x%02X>", &byte) == 1)
        return &t->byte_pieces[2 * byte];
    return piece;
}
