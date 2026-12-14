/**
 * @file tokenizer.h
 * @brief Simple tokenizer utilities and detokenizer for the project.
 *
 * This header declares a minimal Tokenizer that holds a mapping from token
 * id to UTF-8 strings, and functions to load a vocabulary file, free the
 * tokenizer, and detokenize an array of token ids into a UTF-8 string.
 */

#pragma once
#include <stddef.h>

#define SPACE_PREFIX "Ġ"  // U+0120
#define NEWLINE_TOKEN "Ċ" // U+010A

typedef struct TrieNode {
    int token_id;
    struct TrieNode *children[256];
} TrieNode;

/**
 * @brief Minimal tokenizer mapping token ids to UTF-8 strings.
 *
 * - `id_to_token` is an array of `vocab_size` NUL-terminated UTF-8 strings.
 * - `vocab_size` is the number of tokens in the vocabulary.
 */
typedef struct {
    char **id_to_token; /**< array of NUL-terminated UTF-8 token strings */
    int vocab_size;     /**< number of tokens in `id_to_token` */
    TrieNode *trie_root;
} Tokenizer;

/**
 * @brief Load a vocabulary file into a tokenizer.
 *
 * The vocabulary file format is project-specific (typically one token per
 * line). The function allocates memory for `tok->id_to_token` and copies
 * strings; the caller is responsible for calling `tokenizer_free` later.
 *
 * @param tok Pointer to an uninitialized Tokenizer structure to fill.
 * @param vocab_path Path to the vocabulary file.
 * @return 0 on success, non-zero on failure.
 */
int tokenizer_load_vocab(Tokenizer *tok, const char *vocab_path);

/**
 * @brief Free memory held by the tokenizer.
 *
 * Frees strings in `id_to_token` and the array itself, and resets fields to
 * a safe empty state.
 *
 * @param tok Pointer to the Tokenizer to free.
 */
void tokenizer_free(Tokenizer *tok);

/**
 * @brief Convert token ids into a UTF-8 string.
 *
 * Concatenates tokens corresponding to `ids[0..n_ids-1]` into the `out`
 * buffer. The function will not write more than `out_size` bytes including
 * the terminating NUL. If the output would be truncated, the resulting
 * string is NUL-terminated but incomplete.
 *
 * @param tok Pointer to an initialized Tokenizer.
 * @param ids Array of token ids to convert.
 * @param n_ids Number of token ids in `ids`.
 * @param out Output buffer to receive the concatenated UTF-8 string.
 * @param out_size Size of the output buffer in bytes.
 */
void detokenize(
    const Tokenizer *tok,
    const int *ids,
    size_t n_ids,
    char *out,
    size_t out_size);

/**
 * @brief Encode a text string into token IDs using greedy longest-prefix matching.
 *
 * Spaces are automatically converted to 'Ġ' and newlines to 'Ċ'.
 * 
 * @param tok Tokenizer
 * @param text The input text to encode
 * @param tokens Output array for token IDs
 * @param n_tokens Pointer to integer tracking current token count (will be incremented)
 * @param max_tokens Maximum capacity of the tokens array
 */
void tokenize(const Tokenizer *tok, const char *text, int *tokens, int *n_tokens, int max_tokens);

/**
 * @brief Append a chat message formatted with special tokens.
 *
 * Appends: <|start_of_role|> role <|end_of_role|> content <|end_of_text|>\n
 * If is_generation_trigger is true, omits content and ending tokens.
 *
 * @param tok Tokenizer
 * @param role_name E.g., "system", "user", "assistant"
 * @param content The text content of the message
 * @param tokens Output array for token IDs
 * @param n_tokens Pointer to integer tracking current token count (will be incremented)
 * @param max_tokens Maximum capacity of the tokens array
 * @param is_generation_trigger If 1, only outputs role header to trigger assistant generation
 */
void append_chat_message(const Tokenizer *tok, const char *role_name, const char *content, int *tokens, int *n_tokens, int max_tokens, int is_generation_trigger);

