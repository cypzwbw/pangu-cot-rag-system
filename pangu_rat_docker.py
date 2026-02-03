#15
import torch
import torch_npu
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
import time
from datetime import datetime
import json
import re
import concurrent.futures
from collections import Counter
import hashlib
import gc
import jieba
import jieba.posseg as pseg
from typing import List, Dict, Any, Optional
import threading
from contextlib import contextmanager
from abc import ABC, abstractmethod

print("🚀 CoT-RAG协同推理系统启动 - 华为昇腾NPU版本")

# ========== 配置管理类 ==========
class ConfigManager:
    """配置管理器 - 集中管理所有配置参数"""
    
    NPU_CONFIG = {
        'PYTORCH_NPU_ALLOC_CONF': 'max_split_size_mb:32',
        'HCCL_DETERMINISTIC': '1'
    }
    
    MODEL_CONFIG = {
    'model_path': "/opt/pangu/openPangu-Embedded-1B-V1.1",
    'device': "npu:1",
    'model_name': "openPangu-Embedded-1B-V1.1",  # 新增
    'model_type': "CausalLM"  # 新增
}
    
    GENERATION_CONFIG = {
        'COT_MAX_TOKENS': 600,
        'COT_TEMPERATURE': 0.6,
        'ENHANCEMENT_MAX_TOKENS': 300,
        'FINAL_ANSWER_MAX_TOKENS': 800,
        'MAX_REASONING_NODES': 3,
        'FINAL_ANSWER_MIN_LENGTH': 200,
        'MIN_NODE_CONTENT_LENGTH': 30  # 新增：节点内容最小长度
    }
    
    @classmethod
    def setup_environment(cls):
        """设置NPU环境"""
        for key, value in cls.NPU_CONFIG.items():
            os.environ[key] = value
        
        # 清理NPU缓存
        for i in range(4):
            try:
                torch.npu.set_device(f'npu:{i}')
                torch.npu.empty_cache()
            except:
                pass
        
        gc.collect()
        print("🧹 NPU环境初始化完成")

# ========== 抽象基类 ==========
class IContentProcessor(ABC):
    """内容处理器接口"""
    
    @abstractmethod
    def process(self, content: str, max_tokens: int = 500) -> str:
        """处理内容"""
        pass

class IOutputManager(ABC):
    """输出管理器接口"""
    
    @abstractmethod
    def start_stage(self, stage_name: str, icon: str = "🎯"):
        """开始阶段"""
        pass
    
    @abstractmethod
    def stream_text(self, text: str, title: str = "", delay: float = 0.02, 
                   indent: bool = True, format_text: bool = True):
        """流式输出文本"""
        pass
    
    @abstractmethod
    def end_stage(self, success: bool = True):
        """结束阶段"""
        pass

class IReasoningEngine(ABC):
    """推理引擎接口"""
    
    @abstractmethod
    def generate_reasoning(self, question: str) -> Dict[str, Any]:
        """生成推理结果"""
        pass

# ========== 内容处理模块 ==========
class ContentCondenser(IContentProcessor):
    """智能内容浓缩系统 - 高内聚的内容处理"""
    
    def __init__(self):
        self.redundant_words = [
            '非常', '特别', '极其', '十分', '相当', '比较', '基本上', 
            '实际上', '事实上', '一般来说', '通常来说', '可以说'
        ]
        self.connective_words = ['然后', '接着', '接下来', '另外', '此外', '同时']
        self.key_indicators = ['因为', '所以', '因此', '关键', '重要', '核心', '总结', '结论']
    
    def process(self, content: str, max_tokens: int = 500) -> str:
        """浓缩内容到指定的token限制内"""
        if not content or len(content) <= max_tokens:
            return content
            
        structure = self._analyze_content_structure(content)
        condensed_content = self._progressive_condensation(content, structure, max_tokens)
        
        return condensed_content
    
    def _analyze_content_structure(self, content: str) -> Dict[str, Any]:
        """分析内容结构"""
        paragraphs = re.split(r'\n\n+', content)
        sentences = re.split(r'[。！？]', content)
        
        return {
            "paragraphs": [p.strip() for p in paragraphs if p.strip()],
            "sentences": [s.strip() for s in sentences if s.strip()],
            "total_length": len(content)
        }
    
    def _progressive_condensation(self, content: str, structure: Dict[str, Any], max_tokens: int) -> str:
        """渐进式浓缩"""
        current_content = content
        iteration = 0
        max_iterations = 3
        
        while len(current_content) > max_tokens and iteration < max_iterations:
            iteration += 1
            compression_ratio = max_tokens / len(current_content)
            
            if compression_ratio > 0.7:
                current_content = self._light_condensation(current_content)
            elif compression_ratio > 0.4:
                current_content = self._medium_condensation(current_content, structure, compression_ratio)
            else:
                current_content = self._heavy_condensation(current_content, structure)
            
            structure = self._analyze_content_structure(current_content)
        
        if len(current_content) > max_tokens:
            current_content = self._smart_truncation(current_content, max_tokens)
        
        return current_content
    
    def _light_condensation(self, content: str) -> str:
        """轻度浓缩：删除冗余词语"""
        condensed = content
        for word in self.redundant_words:
            condensed = condensed.replace(word, '')
        
        for word in self.connective_words:
            pattern = f'{word}[，、]?{word}'
            condensed = re.sub(pattern, word, condensed)
        
        return condensed
    
    def _medium_condensation(self, content: str, structure: Dict[str, Any], compression_ratio: float) -> str:
        """中度浓缩：删除次要句子"""
        sentences = structure["sentences"]
        if len(sentences) <= 3:
            return content
        
        important_sentences = []
        for i, sentence in enumerate(sentences):
            importance = self._calculate_sentence_importance(sentence, i, len(sentences))
            if importance > 0.5:
                important_sentences.append(sentence)
        
        if len(important_sentences) * 50 > len(content) * compression_ratio:
            scored_sentences = []
            for i, sentence in enumerate(sentences):
                score = self._calculate_sentence_importance(sentence, i, len(sentences))
                scored_sentences.append((sentence, score))
            
            scored_sentences.sort(key=lambda x: x[1], reverse=True)
            target_count = max(3, int(len(sentences) * compression_ratio))
            important_sentences = [s for s, _ in scored_sentences[:target_count]]
        
        return '。'.join(important_sentences) + '。'
    
    def _heavy_condensation(self, content: str, structure: Dict[str, Any]) -> str:
        """重度浓缩：只保留核心信息"""
        sentences = structure["sentences"]
        
        core_sentences = []
        
        if sentences:
            core_sentences.append(sentences[0])
        
        if len(sentences) > 1:
            core_sentences.append(sentences[-1])
        
        for sentence in sentences[1:-1] if len(sentences) > 2 else []:
            if any(indicator in sentence for indicator in self.key_indicators):
                if len(core_sentences) < 5:
                    condensed_sentence = self._condense_sentence(sentence, 0.5)
                    core_sentences.append(condensed_sentence)
        
        return '。'.join(core_sentences) + '。'
    
    def _calculate_sentence_importance(self, sentence: str, position: int, total_sentences: int) -> float:
        """计算句子重要性"""
        score = 0.0
        
        if position == 0:
            score += 0.4
        elif position == total_sentences - 1:
            score += 0.3
        elif position < 3:
            score += 0.2
        elif position > total_sentences - 3:
            score += 0.1
        
        if any(term in sentence for term in self.key_indicators):
            score += 0.3
        
        sentence_length = len(sentence)
        if 20 <= sentence_length <= 100:
            score += 0.2
        elif sentence_length > 100:
            score += 0.1
        
        return min(score, 1.0)
    
    def _condense_sentence(self, sentence: str, compression_ratio: float) -> str:
        """浓缩单个句子"""
        words = list(jieba.cut(sentence))
        if len(words) <= 6:
            return sentence
        
        condensed = re.sub(r'非常|特别|极其|十分|相当', '', sentence)
        
        if len(condensed) > len(sentence) * compression_ratio:
            words_pos = pseg.cut(sentence)
            core_words = []
            for word, pos in words_pos:
                if pos.startswith(('n', 'v', 'a')) and len(word) > 1:
                    core_words.append(word)
            
            if len(core_words) >= 3:
                condensed = ''.join(core_words[:8])
        
        return condensed.strip()
    
    def _smart_truncation(self, content: str, max_tokens: int) -> str:
        """智能截断：在完整句子处截断"""
        sentences = re.split(r'([。！？])', content)
        truncated = ""
        
        for i in range(0, len(sentences), 2):
            if i + 1 < len(sentences):
                sentence = sentences[i] + sentences[i+1]
            else:
                sentence = sentences[i]
                
            if len(truncated + sentence) <= max_tokens:
                truncated += sentence
            else:
                break
        
        if len(truncated) < max_tokens * 0.3:
            paragraphs = re.split(r'\n\n+', content)
            if paragraphs:
                truncated = paragraphs[0]
                if len(truncated) > max_tokens:
                    sentences = re.split(r'([。！？])', truncated)
                    truncated = ""
                    for i in range(0, len(sentences), 2):
                        if i + 1 < len(sentences):
                            sentence = sentences[i] + sentences[i+1]
                        else:
                            sentence = sentences[i]
                            
                        if len(truncated + sentence) <= max_tokens:
                            truncated += sentence
                        else:
                            break
        
        return truncated

# ========== 输出管理模块 ==========
class StreamOutputManager(IOutputManager):
    """流式输出管理器 - 高内聚的输出控制"""
    
    def __init__(self):
        self.current_stage = ""
        self.progress_chars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.progress_index = 0
        self.progress_thread = None
        self.stop_progress = False
        self.lock = threading.Lock()
    
    def start_stage(self, stage_name: str, icon: str = "🎯"):
        """开始阶段"""
        with self.lock:
            self.current_stage = stage_name
            self.stop_progress = False
            print(f"\n{icon} {stage_name}")
            print("─" * 50)
            
            self.progress_thread = threading.Thread(target=self._show_progress, daemon=True)
            self.progress_thread.start()
    
    def _show_progress(self):
        """显示进度指示器"""
        while not self.stop_progress:
            with self.lock:
                char = self.progress_chars[self.progress_index]
                print(f"\r{char} 处理中...", end="", flush=True)
                self.progress_index = (self.progress_index + 1) % len(self.progress_chars)
            time.sleep(0.3)
    
    def stream_text(self, text: str, title: str = "", delay: float = 0.02, 
                   indent: bool = True, format_text: bool = True):
        """流式输出文本 - 增强版，支持格式控制"""
        if not text or not text.strip():
            return
        
        with self.lock:
            was_running = not self.stop_progress
            if was_running:
                self.stop_progress = True
                time.sleep(0.1)
                print("\r" + " " * 30 + "\r", end="", flush=True)
            
            try:
                if title:
                    print(f"📝 {title}:")
                
                cleaned_text = self._clean_markdown(text) if format_text else text
                paragraphs = self._smart_split_paragraphs(cleaned_text)
                
                for para in paragraphs:
                    if not para.strip():
                        continue
                    
                    print()  # 新段落换行
                    
                    if indent:
                        # 中文段落首行缩进：两个全角空格
                        print("　　", end="", flush=True)
                    
                    # 逐字符输出
                    for char in para:
                        print(char, end="", flush=True)
                        time.sleep(delay)
                    
                    print()  # 段落结束换行
                    
            finally:
                if was_running:
                    self.stop_progress = False
                    self.progress_thread = threading.Thread(target=self._show_progress, daemon=True)
                    self.progress_thread.start()
    
    def _clean_markdown(self, text: str) -> str:
        """清理Markdown标记"""
        text = re.sub(r'#+\s*', '', text)
        text = re.sub(r'[-*]\s*', '', text)
        text = re.sub(r'```[\w]*', '', text)
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        text = re.sub(r'\*(.*?)\*', r'\1', text)
        text = re.sub(r'^>\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'\|.*?\|', '', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = text.strip()
        
        return text
    
    def _smart_split_paragraphs(self, text: str) -> List[str]:
        """智能段落分割"""
        # 首先按空行分割
        paragraphs = re.split(r'\n\s*\n', text)
        result = []
        
        for para in paragraphs:
            if not para.strip():
                continue
                
            # 清理段落内的多余空格
            para = re.sub(r'\s+', ' ', para.strip())
            
            # 对于长段落，按句子分割但保持连贯性
            if len(para) > 200:
                sentences = re.split(r'([。！？])', para)
                merged = []
                current = ""
                
                for i in range(0, len(sentences), 2):
                    if i + 1 < len(sentences):
                        sentence = sentences[i] + sentences[i+1]
                    else:
                        sentence = sentences[i]
                    
                    if len(current + sentence) < 150:  # 合并短句
                        current += sentence
                    else:
                        if current:
                            merged.append(current)
                        current = sentence
                
                if current:
                    merged.append(current)
                result.extend(merged)
            else:
                result.append(para)
        
        return result
    
    def end_stage(self, success: bool = True):
        """结束阶段"""
        with self.lock:
            self.stop_progress = True
            time.sleep(0.1)
            print("\r" + " " * 30 + "\r", end="", flush=True)
            status = "✅ 完成" if success else "❌ 失败"
            print(f"{status}\n")

# ========== 文本处理模块 ==========
class ChineseTextProcessor:
    """中文文本处理器 - 高内聚的文本处理"""
    
    def __init__(self):
        jieba.initialize()
        self.stop_words = {'这是', '可以', '我们', '他们', '一个', '一些', '进行', '通过'}
    
    def extract_keyphrases(self, text: str, max_phrases: int = 5) -> List[str]:
        """提取中文关键短语"""
        words = jieba.cut(text)
        word_freq = Counter(words)
        
        filtered_words = [(word, freq) for word, freq in word_freq.items() 
                         if word not in self.stop_words and len(word) >= 2]
        filtered_words.sort(key=lambda x: x[1], reverse=True)
        
        return [word for word, freq in filtered_words[:max_phrases]]

# ========== 模型管理模块 ==========
class ModelManager:
    """模型管理器 - 高内聚的模型管理"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.response_cache = {}
        self.content_condenser = ContentCondenser()
    
    def load_model(self) -> bool:
        """加载模型到NPU"""
        try:
            device = ConfigManager.MODEL_CONFIG['device']
            torch.npu.set_device(device)
            print(f"🎯 尝试在 {device} 上加载模型...")
            
            # 添加：打印昇腾运行信息
            print("🔄 基于华为昇腾NPU运行")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                ConfigManager.MODEL_CONFIG['model_path'], 
                trust_remote_code=True, 
                local_files_only=True
            )
            
            print("✅ Tokenizer加载完成")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                ConfigManager.MODEL_CONFIG['model_path'],
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map=device,
                low_cpu_mem_usage=True,
                local_files_only=True
            )
            
            print(f"📊 模型已加载到: {self.model.device}")
            
            # ========== 新增：打印模型结构信息 ==========
            print("\n📋 模型结构信息:")
            print("=" * 40)
            print(f"模型名称: openPangu-Embedded-1B-V1.1")
            print(f"模型类型: {self.model.config.model_type}")
            print(f"隐藏层维度: {self.model.config.hidden_size}")
            print(f"注意力头数: {self.model.config.num_attention_heads}")
            print(f"层数: {self.model.config.num_hidden_layers}")
            print(f"词汇表大小: {self.model.config.vocab_size}")
            print(f"最大序列长度: {self.model.config.max_position_embeddings}")
            
            # 计算并打印参数数量
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"总参数: {total_params:,} (可训练: {trainable_params:,})")
            
            # 格式化显示参数数量
            if total_params >= 1e9:
                print(f"参数规模: {total_params/1e9:.1f}B")
            elif total_params >= 1e6:
                print(f"参数规模: {total_params/1e6:.1f}M")
            print("=" * 40)
            # ========== 新增结束 ==========
            
            return True
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return False
    
    def generate(self, prompt: str, max_tokens: int = 500, temperature: float = 0.7, 
                system_prompt: Optional[str] = None, retry_count: int = 2) -> str:
        """模型生成函数"""
        if system_prompt is None:
            system_prompt = "你是一个严谨的AI助手，请提供准确、有用的信息。请使用纯文本格式，不要使用Markdown。"
        
        full_prompt = f"{system_prompt}\n\n用户：{prompt}\n\n助手："
        
        cache_key = hashlib.md5(f"{full_prompt}_{max_tokens}_{temperature}".encode()).hexdigest()
        
        if cache_key in self.response_cache:
            return self.response_cache[cache_key]
        
        for attempt in range(retry_count):
            try:
                torch.npu.empty_cache()
                gc.collect()
                
                if len(full_prompt) > 1000:
                    full_prompt = full_prompt[:1000]
                
                inputs = self.tokenizer(
                    full_prompt, 
                    return_tensors="pt", 
                    truncation=True, 
                    max_length=512
                ).to(ConfigManager.MODEL_CONFIG['device'])
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        do_sample=True,
                        top_p=0.9,
                        pad_token_id=self.tokenizer.eos_token_id,
                        repetition_penalty=1.1
                    )
                
                full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                if full_response.startswith(full_prompt):
                    response = full_response[len(full_prompt):].strip()
                else:
                    response = full_response
                
                response = self._clean_markdown(response)
                
                if response and len(response.strip()) > 10:
                    estimated_length = len(response)
                    if estimated_length > max_tokens:
                        condensed_response = self.content_condenser.process(response, max_tokens)
                        response = condensed_response
                    
                    self.response_cache[cache_key] = response
                    return response
                    
            except Exception as e:
                if attempt == retry_count - 1:
                    print(f"❌ 生成失败: {e}")
                torch.npu.empty_cache()
                gc.collect()
                continue
        
        return "抱歉，生成回答时出现错误。"
    
    def _clean_markdown(self, text: str) -> str:
        """清理Markdown标记"""
        text = re.sub(r'#+\s*', '', text)
        text = re.sub(r'[-*]\s*', '', text)
        text = re.sub(r'```[\w]*', '', text)
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
        text = re.sub(r'\*(.*?)\*', r'\1', text)
        text = re.sub(r'`(.*?)`', r'\1', text)
        text = re.sub(r'!\[.*?\]\(.*?\)', '', text)
        text = re.sub(r'\[.*?\]\(.*?\)', '', text)
        text = re.sub(r'^\s*[-*+]\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\s*\d+\.\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\s*>+\s*', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\s*\|.*\|\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'_{2,}', '', text)
        text = re.sub(r'<.*?>', '', text)
        
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        text = text.strip()
        
        return text

# ========== 异步处理模块 ==========
class AsyncProcessor:
    """异步处理器 - 协调异步任务"""
    
    def __init__(self, output_manager: IOutputManager):
        self.thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
        self.output_manager = output_manager
    
    @contextmanager
    def streaming_stage(self, stage_name: str, icon: str = "🎯"):
        """流式输出阶段的上下文管理器"""
        self.output_manager.start_stage(stage_name, icon)
        try:
            yield self.output_manager
            self.output_manager.end_stage(True)
        except Exception as e:
            self.output_manager.end_stage(False)
            raise e
    
    def submit_task(self, func, *args, **kwargs):
        """提交异步任务"""
        return self.thread_pool.submit(func, *args, **kwargs)

# ========== 推理组件模块 ==========
class ChainOfThoughtGenerator:
    """思维链生成器 - 高内聚的思维链生成"""
    
    def __init__(self, model_manager: ModelManager, async_processor: AsyncProcessor):
        self.model_manager = model_manager
        self.async_processor = async_processor
    
    def generate_detailed_cot(self, question: str) -> str:
        """生成详细的思维链推理过程"""
        system_prompt = """您是一个严谨的推理专家。请使用思维链方式逐步推理问题。

请使用纯文本格式组织内容，包括：

问题理解
- 分析问题的核心要点

关键概念  
- 解释重要概念和定义

推理过程
- 逐步展示逻辑推理
- 使用清晰的表达

结论
- 总结推理结果

请确保内容完整、逻辑清晰，使用自然的中文表达。"""

        user_prompt = f"""请使用思维链方式详细推理以下问题：

{question}

请确保回答完整，不要中途截断。"""

        with self.async_processor.streaming_stage("生成思维链推理过程", "🧠") as stream_mgr:
            cot = self.model_manager.generate(
                user_prompt,
                max_tokens=ConfigManager.GENERATION_CONFIG['COT_MAX_TOKENS'],
                temperature=ConfigManager.GENERATION_CONFIG['COT_TEMPERATURE'],
                system_prompt=system_prompt
            )
            
            if cot and cot.strip():
                stream_mgr.stream_text(cot, "思维链内容", indent=True)
            else:
                stream_mgr.stream_text("思维链生成内容为空，使用简化推理", "提示", indent=False)
            
        return cot

class ReasoningNodeAnalyzer:
    """推理节点分析器 - 高内聚的节点分析"""
    
    def __init__(self, text_processor: ChineseTextProcessor, async_processor: AsyncProcessor):
        self.text_processor = text_processor
        self.async_processor = async_processor
    
    def extract_reasoning_nodes(self, cot_content: str) -> List[Dict[str, Any]]:
        """从思维链中提取关键推理节点 - 修复空内容问题"""
        if not cot_content or not cot_content.strip():
            return []
            
        with self.async_processor.streaming_stage("分析思维链提取推理节点", "🔍") as stream_mgr:
            paragraphs = re.split(r'\n\n+', cot_content)
            nodes = []
            
            for i, para in enumerate(paragraphs[:ConfigManager.GENERATION_CONFIG['MAX_REASONING_NODES']]):
                para = para.strip()
                # 通用性修复：确保节点内容有足够长度和质量
                if len(para) >= ConfigManager.GENERATION_CONFIG['MIN_NODE_CONTENT_LENGTH'] and self._is_meaningful_content(para):
                    node_type = self._infer_reasoning_type(para)
                    nodes.append({
                        "node_id": i + 1,
                        "content": para,
                        "type": node_type,
                        "enhancement_queries": self._generate_queries(para, node_type)
                    })
            
            # 通用性修复：只有有意义的节点才输出详情
            if nodes:
                stream_mgr.stream_text(f"提取到 {len(nodes)} 个推理节点", "节点统计", indent=False)
                for node in nodes:
                    preview = node['content'][:50] + '...' if len(node['content']) > 50 else node['content']
                    stream_mgr.stream_text(f"节点{node['node_id']} ({node['type']}): {preview}", 
                                         "节点详情", indent=False)
            else:
                stream_mgr.stream_text("未提取到有效推理节点，使用直接推理", "提示", indent=False)
            
        return nodes
    
    def _is_meaningful_content(self, content: str) -> bool:
        """判断内容是否有意义 - 通用性过滤"""
        # 过滤掉过短、重复字符、无意义的内容
        if len(content) < ConfigManager.GENERATION_CONFIG['MIN_NODE_CONTENT_LENGTH']:
            return False
        
        # 检查是否有足够的中文字符
        chinese_chars = re.findall(r'[\u4e00-\u9fff]', content)
        if len(chinese_chars) < 10:  # 至少10个中文字符
            return False
            
        # 检查内容多样性（避免重复字符）
        unique_chars = len(set(content))
        if unique_chars < 15:  # 至少15个不同字符
            return False
            
        return True
    
    def _infer_reasoning_type(self, content: str) -> str:
        """推断推理类型"""
        content_lower = content.lower()
        
        if any(word in content_lower for word in ['问题', '分析', '理解', '核心']):
            return "问题分析"
        elif any(word in content_lower for word in ['概念', '定义', '术语', '含义']):
            return "概念定义"
        elif any(word in content_lower for word in ['推理', '逻辑', '推导', '因为', '所以']):
            return "逻辑推理"
        elif any(word in content_lower for word in ['结论', '总结', '结果', '最终']):
            return "结论总结"
        else:
            return "一般推理"
    
    def _generate_queries(self, content: str, node_type: str) -> List[str]:
        """生成检索查询 - 根据节点类型优化"""
        keywords = self.text_processor.extract_keyphrases(content, 3)
        
        if keywords:
            if node_type == "概念定义":
                return [f"{' '.join(keywords)} 概念定义 详细解释"]
            elif node_type == "逻辑推理":
                return [f"{' '.join(keywords)} 推理过程 逻辑分析"]
            else:
                return [f"{' '.join(keywords)} 相关知识"]
        
        # 备用查询生成策略
        sentences = re.split(r'[。！？]', content)
        if sentences:
            first_sentence = sentences[0].strip()
            if len(first_sentence) > 10:
                return [f"{first_sentence[:30]} 相关解释"]
        
        return [content[:40] + " 相关概念"]

class RetrievalEnhancementSystem:
    """检索增强系统 - 高内聚的知识检索"""
    
    def __init__(self, model_manager: ModelManager, async_processor: AsyncProcessor):
        self.model_manager = model_manager
        self.async_processor = async_processor
        self.knowledge_base = {}
    
    def retrieve_knowledge(self, query: str, context: str = "") -> Dict[str, Any]:
        """检索相关知识"""
        with self.async_processor.streaming_stage(f"检索知识: {query[:20]}...", "📚") as stream_mgr:
            if query in self.knowledge_base:
                knowledge = self.knowledge_base[query]
                stream_mgr.stream_text("从知识库中找到相关内容", "检索结果", indent=False)
            else:
                system_prompt = "您是一个知识渊博的专家，请提供准确、详细的知识解释。使用纯文本格式。"
                knowledge = self.model_manager.generate(
                    f"请详细解释: {query}",
                    max_tokens=400,
                    temperature=0.6,
                    system_prompt=system_prompt
                )
                self.knowledge_base[query] = knowledge
                stream_mgr.stream_text("动态生成新知识", "检索结果", indent=False)
            
            if knowledge and knowledge.strip():
                preview = knowledge[:200] + "..." if len(knowledge) > 200 else knowledge
                stream_mgr.stream_text(preview, "知识内容", indent=True)
            else:
                stream_mgr.stream_text("知识内容为空", "提示", indent=False)
            
        return {"content": knowledge}

class SynergyEnhancementSystem:
    """协同增强系统 - 高内聚的推理增强"""
    
    def __init__(self, model_manager: ModelManager, async_processor: AsyncProcessor):
        self.model_manager = model_manager
        self.async_processor = async_processor
    
    def enhance_reasoning_node(self, reasoning_node: Dict[str, Any], 
                             retrieved_knowledge: Dict[str, Any], 
                             question_context: str) -> str:
        """增强单个推理节点"""
        node_type = reasoning_node["type"]
        
        with self.async_processor.streaming_stage(f"增强{node_type}节点", "🔄") as stream_mgr:
            knowledge_content = retrieved_knowledge.get('content', '')
            if not knowledge_content or not knowledge_content.strip():
                stream_mgr.stream_text("无有效知识用于增强，使用原内容", "提示", indent=False)
                return reasoning_node['content']
            
            enhancement_prompt = f"""基于以下参考知识，改进原推理过程：

参考知识：
{knowledge_content[:300]}

原推理内容：
{reasoning_node['content']}

问题背景：
{question_context}

请基于参考知识增强原推理的深度和准确性，保持推理的连贯性。使用纯文本格式。"""

            enhanced_content = self.model_manager.generate(
                enhancement_prompt,
                max_tokens=ConfigManager.GENERATION_CONFIG['ENHANCEMENT_MAX_TOKENS'],
                temperature=0.4,
                system_prompt="您是一个推理增强专家，请基于专业知识改进思维链推理过程。"
            )
            
            if enhanced_content and enhanced_content.strip():
                stream_mgr.stream_text(enhanced_content, "增强后的内容", indent=True)
            else:
                stream_mgr.stream_text("增强内容为空，使用原内容", "提示", indent=False)
                enhanced_content = reasoning_node['content']
            
        return enhanced_content

# ========== 核心推理引擎 ==========
class CoTRagReasoningEngine(IReasoningEngine):
    """CoT-RAG协同推理引擎 - 低耦合的核心协调器"""
    
    def __init__(self, model_manager: ModelManager, text_processor: ChineseTextProcessor, 
                 output_manager: IOutputManager):
        self.model_manager = model_manager
        self.async_processor = AsyncProcessor(output_manager)
        
        # 初始化组件 - 依赖注入实现低耦合
        self.cot_generator = ChainOfThoughtGenerator(model_manager, self.async_processor)
        self.node_analyzer = ReasoningNodeAnalyzer(text_processor, self.async_processor)
        self.retrieval_system = RetrievalEnhancementSystem(model_manager, self.async_processor)
        self.enhancement_system = SynergyEnhancementSystem(model_manager, self.async_processor)
        
    def generate_reasoning(self, question: str) -> Dict[str, Any]:
        """执行CoT-RAG协同推理"""
        print(f"\n🎯 CoT-RAG协同推理启动")
        print("=" * 60)
        print(f"问题: {question}")
        print("=" * 60)
        
        start_time = time.time()
        
        try:
            # 阶段1: 生成思维链
            cot_draft = self.cot_generator.generate_detailed_cot(question)
            
            # 阶段2: 提取推理节点
            reasoning_nodes = self.node_analyzer.extract_reasoning_nodes(cot_draft)
            
            # 通用性修复：如果没有有效节点，使用简化推理
            if not reasoning_nodes:
                return self._simplified_reasoning(question, start_time)
            
            # 阶段3: 检索增强
            enhanced_nodes = self._enhance_reasoning_nodes(reasoning_nodes, question)
            
            # 阶段4: 重构最终答案
            final_answer = self._reconstruct_enhanced_answer(enhanced_nodes, question)
            
            total_time = time.time() - start_time
            
            print(f"\n📊 推理统计:")
            print(f"   - 总节点数: {len(reasoning_nodes)}")
            print(f"   - 增强节点: {sum(1 for n in enhanced_nodes if n.get('is_enhanced', False))}")
            print(f"   - 总耗时: {total_time:.1f}秒")
            print("=" * 60)
            
            return {
                "question": question,
                "final_answer": final_answer,
                "total_time": total_time,
                "nodes_processed": len(reasoning_nodes)
            }
            
        except Exception as e:
            print(f"❌ CoT-RAG协同推理失败: {e}")
            return self._fallback_generation(question, e)
    
    def _simplified_reasoning(self, question: str, start_time: float) -> Dict[str, Any]:
        """简化推理流程 - 当思维链不完整时使用"""
        with self.async_processor.streaming_stage("使用简化推理流程", "⚡") as stream_mgr:
            stream_mgr.stream_text("思维链分析不充分，直接生成答案", "提示", indent=False)
            
            final_answer = self.model_manager.generate(
                question,
                max_tokens=ConfigManager.GENERATION_CONFIG['FINAL_ANSWER_MAX_TOKENS'],
                temperature=0.5,
                system_prompt="请直接、完整地回答用户的问题，提供详细、准确的信息。"
            )
            
            stream_mgr.stream_text(final_answer, "最终答案", indent=True)
            
            total_time = time.time() - start_time
            
            print(f"\n📊 推理统计:")
            print(f"   - 使用模式: 简化推理")
            print(f"   - 总耗时: {total_time:.1f}秒")
            print("=" * 60)
            
            return {
                "question": question,
                "final_answer": final_answer,
                "total_time": total_time,
                "nodes_processed": 0,
                "simplified": True
            }
    
    def _enhance_reasoning_nodes(self, reasoning_nodes: List[Dict[str, Any]], question: str) -> List[Dict[str, Any]]:
        """增强推理节点"""
        enhanced_nodes = []
        for i, node in enumerate(reasoning_nodes):
            print(f"\n📍 处理节点 {i+1}/{len(reasoning_nodes)} ({node['type']})")
            
            enhanced = False
            for query in node["enhancement_queries"]:
                try:
                    knowledge = self.retrieval_system.retrieve_knowledge(query, question)
                    enhanced_content = self.enhancement_system.enhance_reasoning_node(
                        node, knowledge, question
                    )
                    
                    enhanced_nodes.append({
                        **node,
                        "enhanced_content": enhanced_content,
                        "is_enhanced": True
                    })
                    enhanced = True
                    break
                except Exception as e:
                    print(f"⚠️ 增强失败: {e}")
                    continue
            
            if not enhanced:
                enhanced_nodes.append({
                    **node,
                    "enhanced_content": node["content"],
                    "is_enhanced": False
                })
        
        return enhanced_nodes
    
    def _reconstruct_enhanced_answer(self, enhanced_nodes: List[Dict[str, Any]], question: str) -> str:
        """重构增强后的答案"""
        with self.async_processor.streaming_stage("生成最终答案", "🏗️") as stream_mgr:
            key_insights = []
            for node in enhanced_nodes:
                content = node["enhanced_content"] if node.get("is_enhanced") else node["content"]
                core_idea = self._extract_core_idea(content, node["type"])
                if core_idea and core_idea.strip():
                    key_insights.append(core_idea)
            
            # 通用性修复：确保有关键分析要点
            if not key_insights:
                key_insights = ["基于问题分析进行综合回答"]
            
            reconstruction_prompt = f"""基于以下关键分析要点，为问题提供一个直接、完整、详细的答案：

问题：{question}

关键分析要点：
{chr(10).join(f"- {insight}" for insight in key_insights)}

请直接给出完整的答案，不要重复分析过程。答案应该：
1. 直接回答问题的核心
2. 提供充分的解释和细节
3. 确保答案长度适中
4. 使用自然流畅的中文表达，注意段落格式
5. 不要使用"综上所述"、"总结来说"等过渡语

请直接开始回答："""

            final_answer = self.model_manager.generate(
                reconstruction_prompt,
                max_tokens=ConfigManager.GENERATION_CONFIG['FINAL_ANSWER_MAX_TOKENS'],
                temperature=0.5,
                system_prompt="您是一个专业的答案撰写专家，请基于关键分析要点提供直接、完整、详细的答案。注意使用正确的中文段落格式。"
            )
            
            # 通用性修复：格式后处理
            final_answer = self._format_final_answer(final_answer)
            
            if len(final_answer) < ConfigManager.GENERATION_CONFIG['FINAL_ANSWER_MIN_LENGTH']:
                detailed_prompt = f"请对以下答案进行扩展，使其更加详细和完整：{final_answer}"
                final_answer = self.model_manager.generate(
                    detailed_prompt,
                    max_tokens=600,
                    temperature=0.4,
                    system_prompt="请扩展这个答案，使其更加详细、完整，包含更多解释和细节。"
                )
                final_answer = self._format_final_answer(final_answer)
            
            stream_mgr.stream_text(final_answer, "最终答案", indent=True)
            
        return final_answer
    
    def _format_final_answer(self, answer: str) -> str:
        """格式化最终答案 - 确保段落格式正确"""
        if not answer:
            return answer
            
        # 清理多余的空白字符
        answer = re.sub(r'\n\s*\n', '\n\n', answer.strip())
        
        # 确保段落之间有适当的间距
        paragraphs = re.split(r'\n\n+', answer)
        formatted_paragraphs = []
        
        for para in paragraphs:
            para = para.strip()
            if para:
                # 移除可能的多余空格
                para = re.sub(r' +', ' ', para)
                formatted_paragraphs.append(para)
        
        return '\n\n'.join(formatted_paragraphs)
    
    def _extract_core_idea(self, content: str, node_type: str) -> str:
        """从节点内容中提取核心观点"""
        content = self.model_manager._clean_markdown(content)
        
        if node_type == "问题分析":
            sentences = re.split(r'[。！？]', content)
            if sentences:
                return sentences[0]
        elif node_type == "概念定义":
            sentences = re.split(r'[。！？]', content)
            for sentence in sentences:
                if '是' in sentence or '指' in sentence or '定义' in sentence:
                    return sentence
        elif node_type == "逻辑推理":
            sentences = re.split(r'[。！？]', content)
            for sentence in sentences:
                if '因此' in sentence or '所以' in sentence or '结论' in sentence:
                    return sentence
        elif node_type == "结论总结":
            return content[:100]
        
        return content[:50] + "..." if len(content) > 50 else content
    
    def _fallback_generation(self, question: str, error: Exception) -> Dict[str, Any]:
        """降级处理生成答案"""
        with self.async_processor.streaming_stage("降级处理生成答案", "⚠️") as stream_mgr:
            fallback = self.model_manager.generate(question, max_tokens=500)
            stream_mgr.stream_text(fallback, "降级回答", indent=True)
        
        return {
            "question": question,
            "final_answer": fallback,
            "error": str(error)
        }

# ========== 应用主类 ==========
class CoTRagApplication:
    """CoT-RAG应用主类 - 高层协调器"""
    
    def __init__(self):
        self.model_manager = ModelManager()
        self.text_processor = ChineseTextProcessor()
        self.output_manager = StreamOutputManager()
        self.reasoning_engine = None
    
    def initialize(self) -> bool:
        """初始化应用"""
        ConfigManager.setup_environment()
        
        if not self.model_manager.load_model():
            return False
        
        self.reasoning_engine = CoTRagReasoningEngine(
            self.model_manager, 
            self.text_processor, 
            self.output_manager
        )
        
        return True
    
    def run(self):
        """运行应用"""
        print("\n" + "="*60)
        print("🧠 CoT-RAG协同推理系统 - 华为昇腾NPU版本")
        print("="*60)
        print("核心机制: 思维链与检索增强生成的深度协同")
        print("硬件平台: 华为昇腾NPU 1")
        print("模型: 盘古大模型 - openPangu-Embedded-1B-V1.1")
        
        print("="*60)
        
        while True:
            print("\n请输入您的问题 (输入 'quit' 退出):")
            user_input = input("> ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出']:
                print("感谢使用CoT-RAG协同推理系统！")
                break
                
            if not user_input:
                continue
            
            result = self.reasoning_engine.generate_reasoning(user_input)
            
            print(f"\n🎉 推理完成！")
            print(f"⏱️ 总耗时: {result['total_time']:.1f}秒")

# ========== 主执行函数 ==========
def main():
    """主执行函数"""
    app = CoTRagApplication()
    
    if not app.initialize():
        print("🚨 应用初始化失败，退出程序")
        return
    
    app.run()

if __name__ == "__main__":
    main()