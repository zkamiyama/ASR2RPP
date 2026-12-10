// Checks restored Cohere words against manually specified original UTF-8 byte
// ranges, including multiple normalized scalars from one original character.
// Usage: check_source_offsets model.gguf
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cohere-transcribe/layout.h"
#include "cohere-transcribe/words.h"

struct Expected {
    std::string text;
    size_t begin, end;
};

struct Case {
    std::string name, text;
    std::vector<Expected> words;
};

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const ModelFile model(argv[1], cohere_transcribe::layout);
        const cohere_transcribe::Words words(model);
        const std::vector<Case> cases{
            {"adjacent", "牡蠣", {{"牡", 0, 3}, {"蠣", 3, 6}}},
            {"repeat", "箸箸", {{"箸", 0, 3}, {"箸", 3, 6}}},
            {"four-byte", "𠮷箸𠮷", {{"𠮷", 0, 4}, {"箸", 4, 7}, {"𠮷", 7, 11}}},
            {"nfkc-three", "שּׁ箸", {{"ש", 0, 3}, {"ּ", 0, 3}, {"ׁ", 0, 3}, {"箸", 3, 6}}},
            {"nfkc-two", "ﭏ牡蠣", {{"א", 0, 3}, {"ל", 0, 3}, {"牡", 3, 6}, {"蠣", 6, 9}}},
            {"mixed-width", "©箸😀", {{"©", 0, 2}, {"箸", 2, 5}, {"😀", 5, 9}}},
            {"punctuation", "箸。牡蠣", {{"箸", 0, 3}, {"。", 3, 6}, {"牡", 6, 9}, {"蠣", 9, 12}}},
            {"latin-expansion", "ﬃ箸", {{"f", 0, 3}, {"f", 0, 3}, {"i", 0, 3}, {"箸", 3, 6}}},
            {"surrounded", "橋箸橋", {{"橋", 0, 3}, {"箸", 3, 6}, {"橋", 6, 9}}},
        };
        size_t checked = 0;
        for (const auto &c : cases) {
            std::vector<cohere_transcribe::Word> actual;
            for (const auto &word : words.split(c.text, true)) {
                if (!word.text.empty()) actual.push_back(word);
            }
            if (actual.size() != c.words.size()) {
                throw std::runtime_error(c.name + ": unexpected word count " + std::to_string(actual.size()));
            }
            for (size_t i = 0; i < actual.size(); i++) {
                const auto &a = actual[i];
                const auto &e = c.words[i];
                if (a.text != e.text || a.begin != e.begin || a.end != e.end) {
                    throw std::runtime_error(c.name + ": word " + std::to_string(i) + " is " + a.text +
                        " [" + std::to_string(a.begin) + "," + std::to_string(a.end) + "), expected " + e.text +
                        " [" + std::to_string(e.begin) + "," + std::to_string(e.end) + ")");
                }
                checked++;
            }
            std::cout << c.name << ": " << actual.size() << " exact byte ranges\n";
        }
        std::cout << cases.size() << " cases, " << checked << " exact source byte ranges passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
