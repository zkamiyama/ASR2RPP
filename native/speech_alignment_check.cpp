// Checks Cohere's byte fallback targets and CTC frame constraints with synthetic
// tokenizers and logits. No model weights or audio are loaded.
// Usage: speech-alignment-check <temporary directory>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cohere-transcribe/alignment.h"
#include "cohere-transcribe/decoder.h"
#include "cohere-transcribe/words.h"
#include "gguf.h"
#include "model-file.h"

using namespace cohere_transcribe;

namespace {

const Layout layout = {"asr2rpp-cohere-check", 1, "regenerate the synthetic fixture", [](const ModelFile &) {
                           return std::vector<TensorSpec>{};
                       }};

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

/** A metadata-only fixture with byte fallback and a few ordinary Japanese and Latin tokens. */
void fixture(const std::filesystem::path & path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    gguf_set_val_str(gguf.get(), "general.architecture", "asr2rpp-cohere-check");
    gguf_set_val_u32(gguf.get(), "speech.layout", 1);
    std::vector<std::string> tokens;
    for (int byte = 0; byte < 256; byte++) {
        char token[8];
        std::snprintf(token, sizeof token, "<0x%02X>", byte);
        tokens.push_back(token);
    }
    for (const char * token : {"▁", "が", "長", "い", "で", "す", "です", "。", "a", "b", "�"}) tokens.push_back(token);
    std::vector<const char *> pointers;
    for (const std::string & token : tokens) pointers.push_back(token.c_str());
    // A one-node Darts trie without any mapping leaves every input character unchanged.
    const uint8_t charsmap[] = {4, 0, 0, 0, 0, 0, 0, 0};
    const char * merges[] = {"で す"};
    for (const std::string prefix : {"cohere-transcribe.tokenizer.", "cohere-transcribe.alignment.tokenizer."}) {
        gguf_set_arr_str(gguf.get(), (prefix + "tokens").c_str(), pointers.data(), pointers.size());
        gguf_set_arr_str(gguf.get(), (prefix + "merges").c_str(), merges, 1);
        gguf_set_arr_data(gguf.get(), (prefix + "charsmap").c_str(), GGUF_TYPE_UINT8, charsmap, sizeof charsmap);
    }
    const int32_t placeholder = 0;
    gguf_set_arr_data(gguf.get(), "cohere-transcribe.tokenizer.special_ids", GGUF_TYPE_INT32, &placeholder, 0);
    gguf_set_val_u32(gguf.get(), "speech.sample_rate", 16000);
    gguf_set_val_u32(gguf.get(), "cohere-transcribe.frontend.hop_length", 160);
    gguf_set_val_u32(gguf.get(), "cohere-transcribe.encoder.subsampling_factor", 8);
    gguf_set_val_u32(gguf.get(), "cohere-transcribe.alignment.window_frames", 8);
    gguf_set_val_u32(gguf.get(), "cohere-transcribe.alignment.min_duration_frames", 1);
    gguf_set_val_f64(gguf.get(), "cohere-transcribe.alignment.penalty", 0.1);
    require(gguf_write_to_file(gguf.get(), path.u8string().c_str(), true), "cannot write the synthetic fixture");
}

std::vector<Word> nonempty(const Words & words, const std::string & text, bool unspaced = true) {
    std::vector<Word> out;
    for (const Word & word : words.split(text, unspaced)) if (!word.text.empty()) out.push_back(word);
    return out;
}

std::vector<float> logits(const std::vector<int32_t> & path, size_t classes) {
    std::vector<float> out(path.size() * classes, -20.0f);
    for (size_t i = 0; i < path.size(); i++) out[i * classes + (size_t) path[i]] = 20.0f;
    return out;
}

bool near(double a, double b) { return std::fabs(a - b) < 1e-7; }

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <temporary directory>\n", argv[0]);
        return 2;
    }
    try {
        const std::filesystem::path directory = std::filesystem::u8path(argv[1]);
        std::filesystem::create_directories(directory);
        const std::filesystem::path path = directory / "synthetic-cohere.gguf";
        fixture(path);
        ModelFile model(path.u8string(), layout);
        require(model.tensor_count() == 0, "the fixture must contain no weights");
        const Words words(model);
        const Aligner aligner(model, words.blank());
        int word_cases = 0;
        for (const std::string character : {"箸", "牡", "蠣", "飴", "鮭", "履", "慣", "吐"}) {
            const auto out = nonempty(words, character);
            require(out.size() == 1 && out[0].text == character, "byte fallback must restore " + character);
            require(!out[0].labels.empty(), "restored character must reach the CTC head: " + character);
            require(out[0].begin == 0 && out[0].end == character.size(), "restored source bounds differ");
            word_cases++;
        }
        for (const auto & entry : std::vector<std::pair<std::string, std::vector<std::string>>>{
                 {"牡蠣", {"牡", "蠣"}}, {"箸箸", {"箸", "箸"}},
                 {"zé箸😀", {"z", "é", "箸", "😀"}}, {"�箸が", {"�", "箸", "が"}},
                 {"が長いです。", {"が", "長", "い", "です", "。"}},
                 {"©箸😀", {"©", "箸", "😀"}}}) {
            const auto out = nonempty(words, entry.first);
            require(out.size() == entry.second.size(), "word count differs: " + entry.first);
            size_t offset = 0;
            for (size_t i = 0; i < out.size(); i++) {
                require(out[i].text == entry.second[i], "word text differs: " + entry.first);
                require(out[i].begin == offset && out[i].end == offset + out[i].text.size(), "UTF-8 byte bounds differ");
                offset += out[i].text.size();
            }
            word_cases++;
        }
        for (const std::string symbol : {"©", "😀", "�", "。"}) {
            const auto out = nonempty(words, symbol);
            require(out.size() == 1 && out[0].labels.empty(), "symbol must not acquire fabricated CTC labels");
            word_cases++;
        }
        const auto spaced = nonempty(words, "a b", false);
        require(spaced.size() == 2 && spaced[0].text == "a" && spaced[1].text == "b", "spaced-word behavior changed");
        require(words.split("", true).empty(), "empty input must remain empty");
        word_cases += 2;

        const size_t classes = model.str_array("cohere-transcribe.alignment.tokenizer.tokens").size();
        const auto targets = nonempty(words, "吐箸");
        require(targets.size() == 2 && targets[0].labels == std::vector<int32_t>({0xE5, 0x90, 0x90}),
                "the repeated byte label in 吐 must be retained");
        std::vector<int32_t> ctc_path;
        int32_t previous = -1;
        for (const Word & target : targets) {
            for (int32_t label : target.labels) {
                if (label == previous) ctc_path.push_back(words.blank());
                ctc_path.push_back(label);
                previous = label;
            }
        }
        require(ctc_path.size() == 7, "six labels with one adjacent repeat require seven CTC frames");
        const int64_t frames = (int64_t) ctc_path.size() * 8;
        const auto ctc = logits(ctc_path, classes);
        const std::vector<float> boundary((size_t) frames * 2, 0.0f);
        const auto full = aligner.align(targets, ctc, boundary, frames);
        require(!full.untimed && full.split == 1 && full.spans.size() == 6 && full.timed.size() == 2,
                "each restored character must consume its own CTC spans");
        require(near(full.timed[0].start, 0) && near(full.timed[0].end, 0.32)
                    && near(full.timed[1].start, 0.32) && near(full.timed[1].end, 0.56),
                "synthetic head logits must determine each character's own boundaries");

        const auto repeated = nonempty(words, "吐");
        const auto doubled = aligner.align(repeated, logits({0xE5, 0x90}, classes), std::vector<float>(32, 0.0f), 16);
        require(!doubled.untimed && doubled.split == 2 && doubled.spans.size() == 3 && doubled.timed.size() == 1,
                "two 80 ms frames must split into four 40 ms frames for the repeated label");
        const auto short_audio = aligner.align(repeated, logits({0xE5}, classes), std::vector<float>(16, 0.0f), 8);
        require(short_audio.untimed && short_audio.split == 0 && short_audio.timed.empty()
                    && short_audio.error && short_audio.error->find("adjacent repeats") != std::string::npos,
                "insufficient CTC frames must remain untimed");

        model.upgrade_u32("cohere-transcribe.alignment.min_duration_frames", 1000);
        const auto fallback = Aligner(model, words.blank()).align(targets, ctc, boundary, frames);
        require(!fallback.untimed && fallback.error && fallback.timed.size() == full.ctc.size(),
                "impossible word boundaries must retain the existing CTC fallback");
        for (size_t i = 0; i < fallback.timed.size(); i++) {
            require(fallback.timed[i].word == full.ctc[i].word && near(fallback.timed[i].start, full.ctc[i].start)
                        && near(fallback.timed[i].end, full.ctc[i].end), "CTC fallback must not interpolate boundaries");
        }
        require(fallback_attempt_count == 10, "one greedy plus nine retries");
        std::vector<int32_t> cycle(15, 7);
        require(!repetitive_suffix(cycle), "ordinary shorter repetition must not trigger");
        cycle.push_back(7);
        require(repetition_period(cycle) == 1 && trim_repetition(cycle) == std::vector<int32_t>{7},
                "single-token loop is trimmed to one token");
        cycle = {91, 92};
        for (int i = 0; i < 8; ++i) { cycle.push_back(4); cycle.push_back(5); }
        require(repetition_period(cycle) == 2 && trim_repetition(cycle) == std::vector<int32_t>({91,92,4,5}),
                "cycle trim preserves the nonrepeating prefix");
        cycle.push_back(6);
        require(!repetitive_suffix(cycle) && trim_repetition(cycle) == cycle,
                "do not trim nonrepetitive output");
        std::mt19937_64 rng1(123), rng2(123);
        const std::vector<float> choices{-10000.0f,-10000.1f,-10000.2f,-std::numeric_limits<float>::infinity()};
        require(sample_token(choices, 0.0, rng1) == 0, "greedy is argmax");
        bool alternative = false;
        for (int i = 0; i < 100; ++i) {
            const int32_t got = sample_token(choices, 0.4, rng1);
            require(got == sample_token(choices, 0.4, rng2) && got >= 0 && got < 3,
                    "seeded sampling must be deterministic and respect masked logits");
            alternative |= got != 0;
        }
        require(alternative, "positive temperature permits alternatives");
        const std::vector<double> expected_temperatures{0.,.2,.4,.4,.6,.6,.6,.8,.8,1.};
        std::vector<uint64_t> seeds;
        for (size_t i = 0; i < fallback_attempt_count; ++i) {
            require(fallback_attempts[i].temperature == expected_temperatures[i], "temperature schedule");
            seeds.push_back(fallback_seed(0, fallback_attempts[i]));
        }
        std::sort(seeds.begin(), seeds.end());
        require(std::adjacent_find(seeds.begin(), seeds.end()) == seeds.end(), "attempt seeds must differ");
        std::filesystem::remove(path);
        std::cout << "{\"schema_version\":1,\"status\":\"passed\",\"word_cases\":" << word_cases
                  << ",\"ctc_cases\":4,\"fallback_checks\":true,\"model_weights\":false,\"neural_inference\":false}\n";
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Cohere alignment regression: %s\n", e.what());
        return 1;
    }
}
