#include "console_utils.h"
#include "forward.h"
#include "model.h"
#include "model_init.h"
#include "timing.h"
#include "tokenizer.h"
#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define NUM_TOKENS 1000
// #define BASE_DIR "granite-4.0-350m-Q8_0"
#define BASE_DIR "granite-4.0-350m-BF16"
#define TOP_K 1

static const char *STREAM_PREFIX = ">> OUTPUT: ";

int main(void) {
    // Initialize RoPE cache with precomputed cos/sin values
    rope_cache_init();

    // On heap because model is too large for stack
    Model *m = malloc(sizeof(Model));
    CHECK_PTR(m, "malloc model");

    model_init_from_dir(m, BASE_DIR);

    Tokenizer tok = {0};
    char vocab_path[256];
    snprintf(vocab_path, sizeof(vocab_path), "%s/vocab.txt", BASE_DIR);
    if (tokenizer_load_vocab(&tok, vocab_path) != 0) {
        fprintf(stderr, "Error loading vocab\n");
        return 1;
    }

    KVCache *cache = malloc(sizeof(KVCache));
    CHECK_PTR(cache, "malloc KVCache");
    memset(cache, 0, sizeof(KVCache));

    int tokens[NUM_TOKENS + 3];
    int length = 0;

    // --- Something to input ---
    // tokens[length++] = 100257; // <|end_of_text|>
    // tokens[length++] = 13347;  // "Hi"
    // tokens[length++] = 0;      // "!"
    // tokens[length++] = 2028;   // "This"
    // tokens[length++] = 40;     // "I"
    // tokens[length++] = 1097;   // "Ġam"
    // tokens[length++] = 264;    // "Ġa"
    // tokens[length++] = 11190;  // "Ġhelpful"
    // tokens[length++] = 220;    // "Ġ"
    // tokens[length++] = 9906;   // "Hello"

    // --- Other possible input ---
    tokens[length++] = 100264; // <|start_of_role|>
    tokens[length++] = 9125;   // "system"
    tokens[length++] = 100265; // <|end_of_role|>
    tokens[length++] = 2675;   // "You"
    tokens[length++] = 527;    // "Ġare"
    tokens[length++] = 264;    // "Ġa"
    tokens[length++] = 11190;  // "Ġhelpful"
    tokens[length++] = 18328;  // "Ġassistant"
    tokens[length++] = 13;     // "."
    tokens[length++] = 5321;   // "ĠPlease"
    tokens[length++] = 6106;   // "Ġensure"
    tokens[length++] = 14847;  // "Ġresponses"
    tokens[length++] = 527;    // "Ġare"
    tokens[length++] = 6721;   // "Ġprofessional"
    tokens[length++] = 11;     // ","
    tokens[length++] = 13687;  // "Ġaccurate"
    tokens[length++] = 11;     // ","
    tokens[length++] = 323;    // "Ġand"
    tokens[length++] = 6220;   // "Ġsafe"
    tokens[length++] = 13;     // "."
    tokens[length++] = 100257; // <|end_of_text|>
    tokens[length++] = 198;    // \n
    tokens[length++] = 100264; // <|start_of_role|>
    tokens[length++] = 882;    // "user"
    tokens[length++] = 100265; // <|end_of_role|>
    tokens[length++] = 41551;  // "Tell"
    tokens[length++] = 757;    // "Ġme"
    tokens[length++] = 279;    // "Ġthe"
    tokens[length++] = 22807;  // "Ġlongest"
    tokens[length++] = 3446;   // "Ġstory"
    tokens[length++] = 499;    // "Ġyou"
    tokens[length++] = 649;    // "Ġcan"
    tokens[length++] = 13;     // "."
    tokens[length++] = 2360;   // "ĠNo"
    tokens[length++] = 1023;   // "Ġother"
    tokens[length++] = 4860;   // "Ġquestions"
    tokens[length++] = 11;     // ","
    tokens[length++] = 1120;   // "Ġjust"
    tokens[length++] = 733;    // "Ġgo"
    tokens[length++] = 100257; // <|end_of_text|>
    tokens[length++] = 198;    // \n
    tokens[length++] = 100264; // <|start_of_role|>
    tokens[length++] = 78191;  // "assistant"
    tokens[length++] = 100265; // <|end_of_role|>
    tokens[length++] = 100257; // <|end_of_text|>
    tokens[length++] = 198;    // \n

    // --- Standard chat sysprompt ---
    // tokens[length++] = 100264; // <|start_of_role|>
    // tokens[length++] = 9125;   // "system"
    // tokens[length++] = 100265; // <|end_of_role|>
    // tokens[length++] = 2675;   // "You"
    // tokens[length++] = 527;    // "Ġare"
    // tokens[length++] = 264;    // "Ġa"
    // tokens[length++] = 11190;  // "Ġhelpful"
    // tokens[length++] = 18328;  // "Ġassistant"
    // tokens[length++] = 13;     // "."
    // tokens[length++] = 5321;   // "ĠPlease"
    // tokens[length++] = 6106;   // "Ġensure"
    // tokens[length++] = 14847;  // "Ġresponses"
    // tokens[length++] = 527;    // "Ġare"
    // tokens[length++] = 6721;   // "Ġprofessional"
    // tokens[length++] = 11;     // ","
    // tokens[length++] = 13687;  // "Ġaccurate"
    // tokens[length++] = 11;     // ","
    // tokens[length++] = 323;    // "Ġand"
    // tokens[length++] = 6220;   // "Ġsafe"
    // tokens[length++] = 13;     // "."
    // tokens[length++] = 100257; // <|end_of_text|>
    // tokens[length++] = 198;    // \n
    // tokens[length++] = 100264; // <|start_of_role|>
    // tokens[length++] = 882;    // "user"
    // tokens[length++] = 100265; // <|end_of_role|>
    // tokens[length++] = 9906;   // "Hello"
    // tokens[length++] = 100257; // <|end_of_text|>
    // tokens[length++] = 198;    // \n
    // tokens[length++] = 100264; // <|start_of_role|>
    // tokens[length++] = 78191;  // "assistant"
    // tokens[length++] = 100265; // <|end_of_role|>

    int input_length = length;

    char stream_buf[4096];
    detokenize(&tok, tokens, length, stream_buf, sizeof(stream_buf));

    // Initialize throughput tracking
    ThroughputTracker timing;
    timing_init(&timing);

    // Initialize console streaming state
    StreamState console_state = {0};

    fprintf(stderr, "Token number | Token id | Hex token id | Overall (tok/s) | Last 4 (tok/s)\n");
    fprintf(stderr, "-------------------------------------------------------------------------\n");

    // --- Prefill phase ---
    if (input_length > 0) {
        int *prefill_pos = malloc(input_length * sizeof(int));
        for (int i = 0; i < input_length; ++i) {
            prefill_pos[i] = i;
        }
        
        float *prefill_logits = malloc(input_length * TOP_K * sizeof(float));
        int *prefill_indices = malloc(input_length * TOP_K * sizeof(int));

        struct timespec prefill_start, prefill_end;
        clock_gettime(CLOCK_MONOTONIC, &prefill_start);

        forward_sequence(m, cache, tokens, prefill_pos, input_length, 1, NULL, TOP_K, prefill_logits, prefill_indices);

        clock_gettime(CLOCK_MONOTONIC, &prefill_end);
        double elapsed = (prefill_end.tv_sec - prefill_start.tv_sec) + 
                         (prefill_end.tv_nsec - prefill_start.tv_nsec) / 1e9;
        double prefill_tps = input_length / elapsed;
        char prefill_str[32];
        snprintf(prefill_str, sizeof(prefill_str), "PREFILL(%d)", input_length);
        fprintf(stderr, "%12s | %8s | %12s | %15.2f | %14s\n", prefill_str, "-", "-", prefill_tps, "-");

        // The model output for the last prompt token is our first generated token
        // Since we only do greedy decoding right now, we take the top-1 (index 0) of the last token
        int next_id = prefill_indices[(input_length - 1) * TOP_K + 0];
        tokens[length++] = next_id;

        free(prefill_pos);
        free(prefill_logits);
        free(prefill_indices);
    }

    // 5) Generation loop
    for (int pos = input_length; pos < NUM_TOKENS + input_length; ++pos) {
        int token_id = tokens[pos];

        console_clear_previous_stream(&console_state);

        // Number of tokens generated
        int generated_tokens = pos - input_length + 1;

        // Calculate throughput metrics
        float overall_tps, window_tps;
        timing_record_token(&timing, generated_tokens, &overall_tps, &window_tps);

        fprintf(stderr, "%12d | %8d |      0x%05x | %15.2f | %14.2f\n",
                generated_tokens, token_id, token_id, overall_tps, window_tps);

        // Check for end of text token (100257) and exit loop
        if (token_id == 100257) break;

        detokenize(&tok, tokens, length, stream_buf, sizeof(stream_buf));
        printf("%s%s", STREAM_PREFIX, stream_buf);
        fflush(stdout);

        console_update_stream_state(&console_state, STREAM_PREFIX, stream_buf,
                                     console_get_terminal_width());

        // Forward of the model for this token and position
        float topk_logits[TOP_K];
        int topk_indices[TOP_K];
        int pos_arr[1] = {pos};
        forward_sequence(m, cache, &token_id, pos_arr, 1, 1, NULL, TOP_K, topk_logits, topk_indices);

        // Choose next token (greedy argmax since we take the 0-th index of top-K)
        int next_id = topk_indices[0];

        // Append the generated token
        tokens[length++] = next_id;
    }

    printf("%s%s\n", STREAM_PREFIX, stream_buf);

    // 6) Cleanup
    free(cache);
    tokenizer_free(&tok);
    free(m);

    return 0;
}