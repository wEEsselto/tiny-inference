#ifndef TOKENIZER_H
#define TOKENIZER_H

#define TOKEN_BOS 1   // <s>   start of text
#define TOKEN_EOS 2   // </s>  end of text

typedef struct {
    const char *str;    // points into Tokenizer.pieces
    int id;
} TokenIndex;

typedef struct {
    int vocab_size;
    int max_token_length;
    char **pieces;              // (vocab_size) 0-terminated strings
    float *scores;              // (vocab_size) merge priority, higher merges first
    TokenIndex *sorted;         // pieces sorted by string, for binary-search lookup
    char byte_pieces[256 * 2];  // "\x00\0" "\x01\0" ... output for byte tokens <0xXX>
} Tokenizer;

int  tokenizer_load(Tokenizer *t, const char *path);   // returns 0 on success
void tokenizer_free(Tokenizer *t);

// text -> token ids (BPE). Writes at most max_ids ids, returns how many, or -1 if
// they don't fit. Needs max_ids >= strlen(text) + 2 in the worst case.
int tokenizer_encode(const Tokenizer *t, const char *text, int add_bos, int *ids, int max_ids);

// The text of `token`, given the token before it (to drop the space after BOS).
const char *tokenizer_decode(const Tokenizer *t, int prev, int token);

#endif
