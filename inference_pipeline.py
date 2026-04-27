"""
LLM Inference Pipeline with Monitoring
- vLLM OpenAI API 客户端
- GPU/CPU 监控（通过 nvidia-smi）
- 延迟/吞吐统计
- 结果持久化（JSON）
"""

import time
import json
import psutil
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("openai package required: pip install openai")


# ============ 监控模块 ============

class GPUMonitor:
    """GPU 监控（通过 nvidia-smi 查询）"""

    def get_stats(self) -> Optional[Dict]:
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                parts = result.stdout.strip().split(',')
                return {
                    'memory_used_mb': float(parts[0]),
                    'memory_total_mb': float(parts[1]),
                    'utilization_pct': float(parts[2]),
                    'temperature_c': float(parts[3])
                }
        except Exception:
            pass
        return None


class SystemMonitor:
    """系统资源监控"""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self._running = False
        self._thread = None
        self._samples = []

    def _collect(self):
        while self._running:
            sample = {
                'timestamp': time.time(),
                'cpu_percent': psutil.cpu_percent(),
                'memory_percent': psutil.virtual_memory().percent,
                'memory_used_gb': psutil.virtual_memory().used / (1024 ** 3)
            }
            gpu = GPUMonitor().get_stats()
            if gpu:
                sample['gpu'] = gpu
            self._samples.append(sample)
            time.sleep(self.interval)

    def start(self):
        self._running = True
        self._samples = []
        self._thread = threading.Thread(target=self._collect, daemon=True)
        self._thread.start()

    def stop(self) -> List[Dict]:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        return self._samples


# ============ vLLM 客户端 ============

class VLLMClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1"):
        self.client = OpenAI(base_url=base_url, api_key="EMPTY")

    def chat(self, prompt: str, system: str = None,
             max_tokens: int = 512, temperature: float = 0.7) -> Dict[str, Any]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        start = time.time()
        monitor = SystemMonitor(interval=0.5)
        monitor.start()

        response = self.client.chat.completions.create(
            model="/model/Qwen2___5-3B-Instruct",
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature
        )

        latency = time.time() - start
        samples = monitor.stop()

        return {
            'prompt': prompt,
            'response': response.choices[0].message.content,
            'latency_sec': latency,
            'input_tokens': response.usage.prompt_tokens,
            'output_tokens': response.usage.completion_tokens,
            'total_tokens': response.usage.total_tokens,
            'throughput_tps': response.usage.completion_tokens / latency if latency > 0 else 0,
            'system_samples': samples
        }

    def batch_inference(self, prompts: List[str], system: str = None, **kwargs) -> List[Dict]:
        results = []
        for i, prompt in enumerate(prompts):
            result = self.chat(prompt, system, **kwargs)
            result['batch_index'] = i
            results.append(result)
            print(f"[{i+1}/{len(prompts)}] {result['latency_sec']:.2f}s, "
                  f"{result['output_tokens']} tokens, {result['throughput_tps']:.1f} tok/s")
        return results


# ============ Pipeline ============

class InferencePipeline:
    def __init__(self, model_path: str, port: int = 8000):
        self.model_path = model_path
        self.port = port

    def run(self, prompts: List[str], output_file: str,
            system: str = None, **kwargs) -> List[Dict]:
        client = VLLMClient()
        results = client.batch_inference(prompts, system, **kwargs)

        stats = self._aggregate_stats(results)
        output = {
            'metadata': {
                'model': self.model_path,
                'timestamp': datetime.now().isoformat(),
                'num_prompts': len(prompts),
                'aggregate_stats': stats
            },
            'results': results
        }

        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        print(f"\nResults saved to {output_file}")
        print(f"Avg latency: {stats['avg_latency_sec']:.2f}s")
        print(f"Avg throughput: {stats['avg_throughput_tps']:.1f} tok/s")
        return results

    def _aggregate_stats(self, results: List[Dict]) -> Dict:
        latencies = [r['latency_sec'] for r in results]
        throughputs = [r['throughput_tps'] for r in results]
        output_tokens = [r['output_tokens'] for r in results]
        return {
            'avg_latency_sec': sum(latencies) / len(latencies),
            'min_latency_sec': min(latencies),
            'max_latency_sec': max(latencies),
            'avg_throughput_tps': sum(throughputs) / len(throughputs),
            'total_output_tokens': sum(output_tokens),
            'total_time_sec': sum(latencies)
        }


# ============ 主程序 ============

if __name__ == "__main__":
    test_prompts = [
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
        "Write a short poem about artificial intelligence.",
        "What are the benefits of exercise?",
        "How does photosynthesis work?"
    ]

    pipeline = InferencePipeline(
        model_path="c:/Users/lians/qwen_model/Qwen2.5-3B-Instruct",
        port=8000
    )

    results = pipeline.run(
        prompts=test_prompts,
        output_file="c:/Users/lians/inference_pipeline/results.json",
        system="You are a helpful AI assistant."
    )
