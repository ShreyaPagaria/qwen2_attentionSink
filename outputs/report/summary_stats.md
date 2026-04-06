# Benchmark Summary

| mode            | model                      |   start_step |   end_step |   num_points |   final_running_perplexity |   min_running_perplexity |   max_running_perplexity |   mean_latency_sec |   median_latency_sec |   p95_latency_sec |   max_cache_len |   final_cache_len |   max_peak_gpu_mem_mb |
|:----------------|:---------------------------|-------------:|-----------:|-------------:|---------------------------:|-------------------------:|-------------------------:|-------------------:|---------------------:|------------------:|----------------:|------------------:|----------------------:|
| attention_sinks | Qwen/Qwen2.5-0.5B-Instruct |          256 |       2499 |         2244 |                    14.4968 |                  5.97516 |                  53.9541 |          0.0792027 |            0.0869308 |         0.0902604 |            1024 |              1024 |                     0 |
| transformers    | Qwen/Qwen2.5-0.5B-Instruct |          256 |       2499 |         2244 |                    13.8098 |                  1.29283 |                  14.2324 |          0.0402159 |            0.0394631 |         0.0491439 |            2500 |              2500 |                     0 |
| windowed        | Qwen/Qwen2.5-0.5B-Instruct |          256 |       2499 |         2244 |                   124.729  |                  1.29283 |                 124.729  |          0.0427709 |            0.0437179 |         0.0481566 |            2500 |              2500 |                     0 |

## Quick read

- Transformers final running perplexity: 13.8098
- Attention sinks final running perplexity: 14.4968
- Windowed final running perplexity: 124.7293