#include "tokenizer.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *SPACE_PREFIX = "Ġ";  // U+0120
static const char *NEWLINE_TOKEN = "Ċ"; // U+010A

// helper to read a line from file and strip newline
static char *read_line_strip(FILE *f) {
    size_t cap = 256;
    size_t len = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;

    int c;
    while ((c = fgetc(f)) != EOF) {
        if (c == '\n') break;
        if (len + 1 >= cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) {
                free(buf);
                return NULL;
            }
            buf = nb;
        }
        buf[len++] = (char)c;
    }
    if (len == 0 && c == EOF) {
        free(buf);
        return NULL; // end of file
    }
    buf[len] = '\0';
    return buf;
}

int tokenizer_load_vocab(Tokenizer *tok, const char *vocab_path) {
    FILE *f = fopen(vocab_path, "r");
    CHECK_PTR(f, "fopen vocab file");

    // count lines to get vocab size
    int lines = 0;
    {
        int c;
        int in_line = 0;
        while ((c = fgetc(f)) != EOF) {
            if (c == '\n') {
                lines++;
                in_line = 0;
            } else if (!in_line) {
                in_line = 1;
            }
        }
        // if file does not end with newline, count last line
        if (in_line) lines++;
        rewind(f);
    }

    tok->vocab_size = lines;
    tok->id_to_token = calloc(lines, sizeof(char *));
    CHECK_PTR(tok->id_to_token, "calloc id_to_token");

    tok->trie_root = calloc(1, sizeof(TrieNode));
    CHECK_PTR(tok->trie_root, "calloc trie_root");
    tok->trie_root->token_id = -1;

    for (int i = 0; i < lines; ++i) {
        char *line = read_line_strip(f);
        CHECK_PTR(line, "read_line_strip vocab");
        tok->id_to_token[i] = line;

        // Add to Trie
        TrieNode *node = tok->trie_root;
        for (int j = 0; line[j] != '\0'; j++) {
            unsigned char c = (unsigned char)line[j];
            if (!node->children[c]) {
                node->children[c] = calloc(1, sizeof(TrieNode));
                node->children[c]->token_id = -1;
            }
            node = node->children[c];
        }
        // It's possible multiple tokens have the same string in weird vocabs,
        // but we'll overwrite and keep the last (or we could keep first)
        // Granite BPE usually keeps the first if duplicate, but wait, vocab shouldn't have dupes.
        if (node->token_id == -1) {
            node->token_id = i;
        }
    }

    fclose(f);
    return 0;
}

static void free_trie(TrieNode *node) {
    if (!node) return;
    for (int i = 0; i < 256; i++) {
        if (node->children[i]) {
            free_trie(node->children[i]);
        }
    }
    free(node);
}

void tokenizer_free(Tokenizer *tok) {
    if (!tok) return;
    if (tok->id_to_token) {
        for (int i = 0; i < tok->vocab_size; ++i) {
            free(tok->id_to_token[i]);
        }
        free(tok->id_to_token);
        tok->id_to_token = NULL;
    }
    if (tok->trie_root) {
        free_trie(tok->trie_root);
        tok->trie_root = NULL;
    }
    tok->vocab_size = 0;
}

void detokenize(
    const Tokenizer *tok,
    const int *ids,
    size_t n_ids,
    char *out,
    size_t out_size) {
    size_t pos = 0;
    if (out_size == 0) return;

    for (size_t t = 0; t < n_ids; ++t) {
        int id = ids[t];
        if (id < 0 || id >= tok->vocab_size) {
            // unknown token: skip or put something
            const char *unk = "<UNK>";
            size_t len = strlen(unk);
            if (pos + len + 1 >= out_size) break;
            memcpy(out + pos, unk, len);
            pos += len;
            continue;
        }

        const char *piece = tok->id_to_token[id];

        // handle newline tokens within the piece (up to 12)
        const char *newline_pos;
        const char *search_start = piece;
        int newline_count = 0;

        while ((newline_pos = strstr(search_start, NEWLINE_TOKEN)) != NULL && newline_count < 12) {
            // Write everything before this newline token
            size_t prefix_len = newline_pos - search_start;
            if (prefix_len > 0) {
                // Handle space tokens within this segment (up to 128)
                const char *space_pos;
                const char *space_search = search_start;
                int space_count = 0;

                while ((space_pos = strstr(space_search, SPACE_PREFIX)) != NULL &&
                       space_pos < newline_pos && space_count < 128) {
                    // Write everything before this space token
                    size_t before_space_len = space_pos - space_search;
                    if (before_space_len > 0) {
                        if (pos + before_space_len >= out_size) break;
                        memcpy(out + pos, space_search, before_space_len);
                        pos += before_space_len;
                    }

                    // Write the space character
                    if (pos + 1 >= out_size) break;
                    out[pos++] = ' ';

                    // Move past this space token
                    space_search = space_pos + strlen(SPACE_PREFIX);
                    space_count++;
                }

                // Write remaining text after last space token (or all if no space tokens)
                size_t remaining_before_newline = newline_pos - space_search;
                if (remaining_before_newline > 0) {
                    if (pos + remaining_before_newline >= out_size) break;
                    memcpy(out + pos, space_search, remaining_before_newline);
                    pos += remaining_before_newline;
                }
            }

            // Write the newline character
            if (pos + 1 >= out_size) break;
            out[pos++] = '\n';

            // Move past this newline token
            search_start = newline_pos + strlen(NEWLINE_TOKEN);
            newline_count++;
        }

        // If we found newline tokens, handle the remainder after the last one
        if (newline_count > 0) {
            // Handle space tokens in the remainder (up to 128)
            const char *space_pos;
            const char *space_search = search_start;
            int space_count = 0;

            while ((space_pos = strstr(space_search, SPACE_PREFIX)) != NULL && space_count < 128) {
                // Write everything before this space token
                size_t before_space_len = space_pos - space_search;
                if (before_space_len > 0) {
                    if (pos + before_space_len >= out_size) break;
                    memcpy(out + pos, space_search, before_space_len);
                    pos += before_space_len;
                }

                // Write the space character
                if (pos + 1 >= out_size) break;
                out[pos++] = ' ';

                // Move past this space token
                space_search = space_pos + strlen(SPACE_PREFIX);
                space_count++;
            }

            // Write remaining text after last space token
            size_t remaining_len = strlen(space_search);
            if (remaining_len > 0) {
                if (pos + remaining_len >= out_size) break;
                memcpy(out + pos, space_search, remaining_len);
                pos += remaining_len;
            }
            continue;
        }

        // No newline tokens found - handle space tokens (up to 128)
        const char *space_pos;
        const char *space_search = piece;
        int space_count = 0;

        while ((space_pos = strstr(space_search, SPACE_PREFIX)) != NULL && space_count < 128) {
            // Write everything before this space token
            size_t before_space_len = space_pos - space_search;
            if (before_space_len > 0) {
                if (pos + before_space_len >= out_size) break;
                memcpy(out + pos, space_search, before_space_len);
                pos += before_space_len;
            }

            // Write the space character
            if (pos + 1 >= out_size) break;
            out[pos++] = ' ';

            // Move past this space token
            space_search = space_pos + strlen(SPACE_PREFIX);
            space_count++;
        }

        // Write remaining text after last space token (or all if no space tokens found)
        size_t remaining_len = strlen(space_search);
        if (remaining_len > 0) {
            if (pos + remaining_len >= out_size) break;
            memcpy(out + pos, space_search, remaining_len);
            pos += remaining_len;
        }
    }

    if (pos >= out_size) pos = out_size - 1;
    out[pos] = '\0';
}

void tokenize(const Tokenizer *tok, const char *text, int *tokens, int *n_tokens, int max_tokens) {
    if (!text || !tok || !tok->trie_root) return;

    // Convert spaces to Ġ (C4 A0) and newlines to Ċ (C4 8A) in a temporary buffer
    size_t len = strlen(text);
    char *buf = malloc(len * 2 + 1); // Max possible size if every char is replaced by 2 bytes
    if (!buf) return;
    
    size_t buf_len = 0;
    for (size_t i = 0; i < len; i++) {
        if (text[i] == ' ') {
            buf[buf_len++] = (char)0xC4;
            buf[buf_len++] = (char)0xA0;
        } else if (text[i] == '\n') {
            buf[buf_len++] = (char)0xC4;
            buf[buf_len++] = (char)0x8A;
        } else {
            buf[buf_len++] = text[i];
        }
    }
    buf[buf_len] = '\0';

    // Greedy matching
    size_t i = 0;
    while (i < buf_len && *n_tokens < max_tokens) {
        TrieNode *node = tok->trie_root;
        int match_id = -1;
        size_t match_len = 0;
        
        for (size_t j = i; j < buf_len; j++) {
            unsigned char c = (unsigned char)buf[j];
            node = node->children[c];
            if (!node) break;
            if (node->token_id != -1) {
                match_id = node->token_id;
                match_len = j - i + 1;
            }
        }
        
        if (match_id != -1) {
            tokens[(*n_tokens)++] = match_id;
            i += match_len;
        } else {
            // unknown byte fallback, just skip
            i++;
        }
    }
    
    free(buf);
}

void append_chat_message(const Tokenizer *tok, const char *role_name, const char *content, int *tokens, int *n_tokens, int max_tokens, int is_generation_trigger) {
    int start_role_id = 100264; // <|start_of_role|>
    int end_role_id   = 100265; // <|end_of_role|>
    int eot_id        = 100257; // <|end_of_text|>
    int newline_id    = 198;    // \n (or Ċ)

    if (*n_tokens < max_tokens) tokens[(*n_tokens)++] = start_role_id;
    tokenize(tok, role_name, tokens, n_tokens, max_tokens);
    if (*n_tokens < max_tokens) tokens[(*n_tokens)++] = end_role_id;
    
    if (!is_generation_trigger) {
        tokenize(tok, content, tokens, n_tokens, max_tokens);
        if (*n_tokens < max_tokens) tokens[(*n_tokens)++] = eot_id;
        if (*n_tokens < max_tokens) tokens[(*n_tokens)++] = newline_id;
    }
}