// Streaming output parser: feed model outputs one byte at a time and check reasoning / content / tool calls.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/chat.h"

static int fails;

static size_t want_live;   // when set: the arguments must have grown at least this long before the call ended

static void run(const char *name, const char *out, bool thinking, const char *tools_json, const char *want_r,
                const char *want_c, const char *want_tools_substr) {
    char err[64];
    jval *tools = tools_json ? json_parse(tools_json, strlen(tools_json), err, sizeof err) : NULL;
    chat_parser p;
    chat_parser_init(&p, thinking, tools);
    char r[4096] = "", c[4096] = "";
    const char *dr, *dc;
    size_t nr, nc;
    // The calls are also read while they are written, after every byte. Each view must be the start of the next
    // one and of the finished call: a client is sent only the difference.
    char *views[512];
    size_t nviews = 0;
    for (size_t i = 0; out[i]; i++) {
        chat_parser_feed(&p, out + i, 1, &dr, &nr, &dc, &nc);
        strncat(r, dr, nr);
        strncat(c, dc, nc);
        char *view = chat_parser_calls_so_far(&p);
        if (view && nviews < 512) views[nviews++] = view;
        else free(view);
    }
    char *tc = chat_parser_finish(&p, &dr, &nr, &dc, &nc);
    strncat(r, dr, nr);
    strncat(c, dc, nc);
    bool stable = true;
    size_t longest = 0;
    for (size_t v = 0; v < nviews; v++) {
        jval *now = json_parse(views[v], strlen(views[v]), err, sizeof err);
        const char *later_text = v + 1 < nviews ? views[v + 1] : tc;
        jval *later = later_text ? json_parse(later_text, strlen(later_text), err, sizeof err) : NULL;
        if (!now || !later) stable = false;
        for (size_t k = 0; stable && json_at(now, k); k++) {
            const char *a = json_str(json_path(json_at(now, k), "function.arguments"), "");
            const char *b = json_str(json_path(json_at(later, k), "function.arguments"), NULL);
            if (!b || strncmp(a, b, strlen(a)) ||
                strcmp(json_str(json_path(json_at(now, k), "function.name"), ""),
                       json_str(json_path(json_at(later, k), "function.name"), "?")) ||
                strcmp(json_str(json_get(json_at(now, k), "id"), ""), json_str(json_get(json_at(later, k), "id"), "?")))
                stable = false;
            if (strlen(a) > longest) longest = strlen(a);
        }
        json_free(now);
        json_free(later);
        free(views[v]);
    }
    if (want_live && longest < want_live) stable = false;   // the call was visible before it was finished
    bool ok = stable && !strcmp(r, want_r) && !strcmp(c, want_c) &&
              (want_tools_substr ? tc && strstr(tc, want_tools_substr) : tc == NULL);
    printf("%-28s %s\n", name, ok ? "ok" : "FAIL");
    if (!ok) { printf("  reasoning [%s]\n  content   [%s]\n  tools     %s\n  views stable: %d, longest %zu\n", r, c, tc ? tc : "(none)", stable, longest); fails++; }
    free(tc);
    chat_parser_free(&p);
    json_free(tools);
}

int main(void) {
    const char *tools = "[{\"type\":\"function\",\"function\":{\"name\":\"run_c\",\"parameters\":{\"type\":\"object\",\"properties\":"
                        "{\"source\":{\"type\":\"string\"},\"timeout\":{\"type\":\"number\"},\"args\":{\"type\":\"array\"}}}}}]";
    run("think + answer", "Let me think.\nOK\n</think>\n\nThe answer is 42.", true, NULL, "Let me think.\nOK", "The answer is 42.", NULL);
    run("no thinking", "Direct answer.\n\nSecond paragraph.", false, NULL, "", "Direct answer.\n\nSecond paragraph.", NULL);
    run("tool call with C source",
        "plan\n</think>\n\nI'll compile it.\n\n<tool_call>\n<function=run_c>\n<parameter=source>\n#include <stdio.h>\n"
        "int main(void) { puts(\"hi\\n\"); return 0; }\n</parameter>\n<parameter=timeout>\n2.5\n</parameter>\n"
        "<parameter=args>\n[\"-O2\", \"x\"]\n</parameter>\n</function>\n</tool_call>",
        true, tools, "plan", "I'll compile it.",
        "\"arguments\": \"{\\\"source\\\": \\\"#include <stdio.h>\\\\nint main(void) { puts(\\\\\\\"hi\\\\\\\\n\\\\\\\"); return 0; }\\\", "
        "\\\"timeout\\\": 2.5, \\\"args\\\": [\\\"-O2\\\", \\\"x\\\"]}\"");
    run("string param that looks numeric",
        "x\n</think>\n\n<tool_call>\n<function=run_c>\n<parameter=source>\n123\n</parameter>\n</function>\n</tool_call>",
        true, tools, "x", "", "\\\"source\\\": \\\"123\\\"");
    run("two tool calls",
        "</think>\n\n<tool_call>\n<function=run_c>\n<parameter=source>\na\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=run_c>\n<parameter=source>\nb\n</parameter>\n</function>\n</tool_call>",
        true, tools, "", "", "\"index\": 1");
    run("unknown tool, json value",
        "</think>\n\n<tool_call>\n<function=other>\n<parameter=n>\n7\n</parameter>\n<parameter=s>\nhello\n</parameter>\n</function>\n</tool_call>",
        true, tools, "", "", "{\\\"n\\\": 7, \\\"s\\\": \\\"hello\\\"}");
    run("near-miss function name",
        "</think>\n\n<tool_call>\n<function=run.c>\n<parameter=source>\na\n</parameter>\n</function>\n</tool_call>",
        true, tools, "", "", "\"name\": \"run_c\"");
    run("near-miss parameter name",
        "</think>\n\n<tool_call>\n<function=run_c>\n<parameter=Timeout>\n3\n</parameter>\n<parameter=sourse>\nb\n</parameter>\n"
        "</function>\n</tool_call>",
        true, tools, "", "", "{\\\"timeout\\\": 3, \\\"source\\\": \\\"b\\\"}");
    run("far name is left alone",
        "</think>\n\n<tool_call>\n<function=compile>\n<parameter=source>\na\n</parameter>\n</function>\n</tool_call>",
        true, tools, "", "", "\"name\": \"compile\"");
    run("newlines inside reasoning", "a\n\nb\n</think>\nc", true, NULL, "a\n\nb", "c", NULL);
    // A long string value is visible while it is written; a multi-byte character is never split.
    want_live = 60;
    run("long source is seen while written",
        "</think>\n\n<tool_call>\n<function=run_c>\n<parameter=source>\n/* caf\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E */\n"
        "#include <stdio.h>\nint main(void)\n{\n    puts(\"a \\\\ b\");\n    return 0;\n}\n</parameter>\n"
        "<parameter=timeout>\n3\n</parameter>\n</function>\n</tool_call>",
        true, tools, "", "", "\\\"timeout\\\": 3}");
    want_live = 0;
    printf("%s\n", fails ? "FAILURES" : "all parser tests passed");
    return fails != 0;
}
