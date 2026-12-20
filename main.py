"""
This is the main Python file that runs the Flask application and the LLM buffering proxy with session history.
"""
import base64
import colorsys
import hmac
import os
import random
import re
import threading
import traceback
import uuid
from datetime import datetime, timedelta, timezone

import requests
from flask import Flask, jsonify, render_template, request
from waitress import serve

app = Flask(__name__, static_folder="static", static_url_path="/static")
os.makedirs("static", exist_ok=True)

# ==========================================
# 环境变量配置
# ==========================================
API_KEY = os.environ.get("API_KEY", "your_api_key")
API_URL = os.environ.get("API_URL", "https://example.com")
MODEL = os.environ.get("MODEL", "@cf/google/gemma-4-26b-a4b-it")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1024"))
MAX_HISTORY = int(os.environ.get("MAX_HISTORY", "10"))
CF_ACCOUNT_ID = os.environ.get("CF_ACCOUNT_ID")
CF_API_TOKEN = os.environ.get("CF_API_TOKEN")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
INDEX_NAME = "wx-kb"

# 主模型不可用时自动切换的备用模型
FALLBACK_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
# 单次取件返回的最大字符数（微信公众号单条消息有长度限制）
REPLY_CHUNK_SIZE = 600

if API_KEY == "your_api_key":
    print("⚠️[安全警告] 未配置 API_KEY 环境变量，当前使用代码里的默认密钥，任何知道该密钥的人都能调用本服务。")

# 线程锁，确保多用户并发访问字典时的绝对安全
pool_lock = threading.Lock()
# 任务池：仅存放当前正在异步计算的瞬时状态 {"user_id": {"status": "processing", "result": ""}}
task_pool = {}
# 历史记录池：持久存放每个用户的上下文历史 {"user_id": [{"role": "user", "content": "..."}, ...]}
history_pool = {}

def clean_markdown_for_wechat(md_text):
    if not md_text:
        return ""

    text = md_text

    # 1. 清理 LaTeX 公式界定符 (如 \[ \], \( \), $$, $)
    # 剥去外衣，释放里面的纯文本和指令
    text = re.sub(r'\\\[(.*?)\\\]', r'\1', text, flags=re.DOTALL)
    text = re.sub(r'\\\((.*?)\\\)', r'\1', text)
    text = re.sub(r'\$\$(.*?)\$\$', r'\1', text, flags=re.DOTALL)
    text = re.sub(r'(?<!\d)\$([^\$\n]+?)\$(?!\d)', r'\1', text)

    # 2. 清除 LaTeX 内联文本包裹器 \text{...}, \textbf{...}, \mathbf{...} 等
    text = re.sub(r'\\(?:text|textbf|mathbf|emph|textit|underline)\{([^}]+)\}', r'\1', text)

    # 3. 处理带文字的延展箭头
    text = re.sub(r'\\xrightarrow\{([^}]+)\}', r' ——[\1]——> ', text)
    text = re.sub(r'\\xleftarrow\{([^}]+)\}', r' <——[\1]—— ', text)
    text = re.sub(r'\\xleftrightarrow\{([^}]+)\}', r' <——[\1]——> ', text)

    # 4. 处理常见分数 \frac{A}{B} 转换为 A/B
    text = re.sub(r'\\frac\{([^}]+)\}\{([^}]+)\}', r'\1/\2', text)

    # 5. 处理大模型最爱用的静态 LaTeX 数学符号
    latex_symbols = {
        r'\\rightarrow': '→',
        r'\\leftarrow': '←',
        r'\\leftrightarrow': '↔',
        r'\\Rightarrow': '⇒',
        r'\\Leftarrow': '⇐',
        r'\\Leftrightarrow': '⇔',
        r'\\uparrow': '↑',
        r'\\downarrow': '↓',
        r'\\times': '×',
        r'\\div': '÷',
        r'\\pm': '±',
        r'\\ge(q)?': '≥',
        r'\\le(q)?': '≤',
        r'\\approx': '≈',
        r'\\neq': '≠',
        r'\\cdot': '·'
    }

    for latex, unicode_char in latex_symbols.items():
        # (?![a-zA-Z]) 防止误杀变体命令
        text = re.sub(latex + r'(?![a-zA-Z])', unicode_char, text)

    # 6. 转换超链接: [文字](URL) -> <a href="URL">文字</a>
    text = re.sub(r'\[([^\]]+)\]\((http[s]?://[^\)]+)\)', r'<a href="\2">\1</a>', text)

    # 7. 转换标题: ### 标题 -> 【标题】
    text = re.sub(r'^#+\s+(.*)$', r'【\1】', text, flags=re.MULTILINE)

    # 8. 移除加粗、斜体和删除线符号
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'~~(.*?)~~', r'\1', text)

    # 9. 优化无序列表 (支持 -, *, +)
    text = re.sub(r'^\s*[-*+]\s+', '• ', text, flags=re.MULTILINE)

    # 10. 优化引用块 (将 > 替换为竖线，视觉上模拟引用效果)
    text = re.sub(r'^\s*>\s+(.*)$', r'| \1', text, flags=re.MULTILINE)

    # 11. 清理多行代码块记号
    text = re.sub(r'```[a-zA-Z]*\n', '\n', text)
    text = re.sub(r'```', '', text)

    # 12. 清理行内单反引号 (`result` -> result)
    text = re.sub(r'`([^`]+)`', r'\1', text)

    # 13. 处理多余的连续换行，保持聊天气泡排版紧凑
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()

def find_smart_split_index(text, max_length=600):
    """智能寻找前 max_length 个字符中最合适的标点符号进行断句"""
    if len(text) <= max_length:
        return len(text)

    segment = text[:max_length]
    # 定义标点符号的优先级（双换行最高，逗号最低）
    punctuation_marks = ['\n\n', '\n', '。', '！', '？', '.', '!', '?', '；', ';', '，', ',']

    for punct in punctuation_marks:
        # 从右向左找，找到这段话里最后一个该类型的标点
        split_index = segment.rfind(punct)
        if split_index != -1:
            # 切割点包含标点符号本身
            return split_index + len(punct)

    # 如果极端情况下 600 字里一个标点都没有，就只能强行硬切
    return max_length

def search_knowledge_base(query_text):
    """从 Cloudflare Vectorize 搜索最相关的文本"""
    if not CF_ACCOUNT_ID or not CF_API_TOKEN:
        return ""

    headers = {"Authorization": f"Bearer {CF_API_TOKEN}"}
    ai_url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/baai/bge-m3"
    query_url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/vectorize/v2/indexes/{INDEX_NAME}/query"

    try:
        # 1. 把用户的问题变成向量
        emb_res = requests.post(ai_url, headers=headers, json={"text": [query_text]}, timeout=30).json()
        if "result" not in emb_res or not emb_res["result"].get("data"):
            print(f"向量化失败: {emb_res.get('errors', emb_res)}")
            return ""
        query_vector = emb_res["result"]["data"][0]

        # 2. 去数据库搜最相似的 3 个段落，并要求返回 metadata（原文）
        search_res = requests.post(query_url, headers=headers, json={
            "vector": query_vector,
            "topK": 3,
            "returnValues": False,
            "returnMetadata": "all"
        }, timeout=30).json()
        if "result" not in search_res or "matches" not in search_res["result"]:
            print(f"知识库检索失败: {search_res.get('errors', search_res)}")
            return ""

        # 3. 拼接搜到的文本
        contexts = [match["metadata"]["text"] for match in search_res["result"]["matches"]]
        return "\n\n---\n\n".join(contexts)
    except Exception as e:
        print(f"检索失败: {e}")
        return ""

# ==========================================
# 联网搜索辅助函数
# ==========================================
def get_web_search_context(query):
    """使用 Tavily API 获取专为 LLM 优化的全网最新信息"""
    if not TAVILY_API_KEY:
        print("⚠️[联网搜索警告] 未配置 TAVILY_API_KEY，已自动跳过网络检索。")
        return ""

    print(f"🌐[Tavily 搜索] 正在全网检索关键词: {query}")
    try:
        url = "https://api.tavily.com/search"
        payload = {
            "api_key": TAVILY_API_KEY,
            "query": query,
            "search_depth": "basic", # basic 速度最快，对于日常问答已经足够
            "max_results": 3,        # 抓取前 3 条核心结果
            "include_answer": False  # 我们只需要参考资料，让咱们自己的大模型来回答
        }

        # 发起请求，设置 15 秒超时防止网络卡顿
        res = requests.post(url, json=payload, timeout=15)

        if res.status_code == 200:
            data = res.json()
            results = data.get("results", [])

            if not results:
                print("⚠️[Tavily 搜索] 未找到相关结果，可能是该关键词过于冷门。")
                return ""

            context = ""
            for i, r in enumerate(results):
                # Tavily 返回的字段名是 title, content, url
                context += f"[{i+1}] 标题：{r.get('title', '')}\n摘要：{r.get('content', '')}\n链接：{r.get('url', '')}\n\n"

            print(f"✅[Tavily 搜索成功] 成功抓取到 {len(results)} 条高质量网络数据！")
            return context

        else:
            print(f"❌[Tavily 搜索异常] HTTP {res.status_code}: {res.text}")
            return ""

    except Exception as e:
        print("❌[Tavily 搜索彻底崩溃] 报错信息如下：")
        traceback.print_exc()
        return ""

# ==========================================
# 混合上下文融合架构 + 高可用双引擎兜底 (Hybrid Context + HA Fallback)
# ==========================================
def fetch_llm(user_id, prompt):
    bj_tz = timezone(timedelta(hours=8))
    current_time = datetime.now(bj_tz).strftime("%Y年%m月%d日 %H:%M %A")

    print(f"🚀启动混合检索流 -> 提问: {prompt}")

    try:
        kb_context = search_knowledge_base(prompt)
    except Exception as e:
        print(f"本地知识库检索异常: {e}")
        kb_context = ""

    try:
        web_context = get_web_search_context(prompt)
    except Exception as e:
        print(f"全网实时搜索异常: {e}")
        web_context = ""

    print(f"📊[混合检索数据量] 知识库: {len(kb_context)} 字 | 全网搜索: {len(web_context)} 字")

    system_role_desc = (
        f"你是一个微信公众号的智能助手。【重要提示：当前真实北京时间是 {current_time}】。\n"
        "为了协助你完成最高质量的回答，后台系统已为你同时检索了【本地私有知识库】和【全网实时搜索引擎】。\n\n"
        "请你展现出色的信息检索与整合能力，严格遵循以下融合逻辑：\n"
        "1. 【信息价值评估】：请自行审视下面的【本地知识库参考资料】。如果其内容与用户提问毫无关联、或者仅包含“未找到/抱歉/无匹配”等系统无货填充词，请在心中果断将其评估为【无效干扰信息】，并在后续回答中【完全忽略它】，仅保留并完全基于【联网搜索资料】进行作答。\n"
        "2. 【深度跨域整合】：如果【本地知识库参考资料】包含了与提问强相关的私有知识（如技术参数、私有文档），同时【联网搜索资料】提供了最新的全网时效性进展（如今日动态、最新新闻），请将两份资料【有机融合】。用最新的联网时效补全私有知识，或用私有知识深化网络信息，给出兼具时效性与专业深度的完美回答。\n"
        "3. 【时间锚定守则】：对于任何涉及时间（今天、今年、近一周、最近）的问题，必须结合系统提供的当前真实北京时间进行严格对齐，拒绝对历史死知识的幻觉。\n"
        "4. 【溯源规范】：如果回答中采用了联网搜索的内容，请务必在回答的尾部另起一行附上参考过的网络原文链接。\n\n"
        f"【本地知识库参考资料】开始：\n{kb_context}\n【本地知识库参考资料】结束。\n\n"
        f"【联网搜索资料】开始：\n{web_context}\n【联网搜索资料】结束。"
    )

    with pool_lock:
        if user_id not in history_pool:
            history_pool[user_id] = []
        history_pool[user_id].append({"role": "user", "content": prompt})
        if len(history_pool[user_id]) > MAX_HISTORY:
            history_pool[user_id] = history_pool[user_id][-MAX_HISTORY:]
        current_messages = list(history_pool[user_id])
        task_pool[user_id] = {"status": "processing", "result": ""}

    system_prompt = {"role": "system", "content": system_role_desc}
    messages_to_send = [system_prompt] + current_messages

    # ==========================================
    # 🌟 核心升级：高可用主备模型轮询策略
    # ==========================================
    models_to_try = [MODEL, FALLBACK_MODEL]  # MODEL 是环境变量里的主模型
    payload = {
        "model": MODEL,
        "messages": messages_to_send,
        "max_tokens": MAX_TOKENS
    }

    success = False
    error_logs = []  # 用于收集每个模型失败的真实原因

    for attempt, current_model in enumerate(models_to_try):
        role_label = "主模型" if attempt == 0 else "备用重火力模型"
        print(f"🔄[切换引擎] 正在呼叫 {role_label}: {current_model}")

        payload["model"] = current_model

        try:
            res = requests.post(API_URL, json=payload, headers={"Authorization": f"Bearer {API_KEY}"}, timeout=180)

            if res.status_code == 200:
                data = res.json()
                # 兼容 OpenAI 格式返回
                response_text = data["choices"][0]["message"]["content"]

                with pool_lock:
                    history_pool[user_id].append({"role": "assistant", "content": response_text})
                    if len(history_pool[user_id]) > MAX_HISTORY:
                        history_pool[user_id] = history_pool[user_id][-MAX_HISTORY:]

                    cleaned_text_for_user = clean_markdown_for_wechat(response_text)
                    task_pool[user_id]["result"] = cleaned_text_for_user
                    task_pool[user_id]["status"] = "done"

                success = True
                print(f"✅ {role_label} 回答成功！")
                break  # 成功拿到数据，直接跳出重试循环

            else:
                error_logs.append(f"[{current_model}] 拒绝响应 HTTP {res.status_code}: {res.text}")

        except requests.exceptions.ReadTimeout:
            error_logs.append(f"[{current_model}] 思考超时 (ReadTimeout)")
        except Exception as e:
            error_logs.append(f"[{current_model}] 发生异常: {str(e)}")

    # 如果把主模型和备选模型都试了一遍还是不行，抛出最终错误
    if not success:
        print("❌所有模型均告溃败:\n" + "\n".join(error_logs))
        with pool_lock:
            # 防御：用户可能在处理期间调用了 /clear，任务/历史已被删除时不再回写，避免 KeyError
            task = task_pool.get(user_id)
            if task is not None:
                task["result"] = "大模型可能遇到了无法解答或涉及安全限制的难题，全部罢工了。换个简单的问法试试吧！"
                task["status"] = "error"
            # 撤回用户最后一次发送的问题，避免污染历史上下文
            history = history_pool.get(user_id)
            if history and history[-1]["role"] == "user":
                history.pop()

# ==========================================
# 极简鉴权拦截器
# ==========================================
def verify_auth():
    """验证请求头中的 Authorization 是否与本地 API_KEY 匹配"""
    auth_header = request.headers.get("Authorization")
    # 使用恒定时间比较，避免通过响应耗时差异推测密钥
    return hmac.compare_digest(auth_header or "", f"Bearer {API_KEY}")

# ==========================================
# 画图后台逻辑
# ==========================================
def generate_image(user_id, prompt):
    with pool_lock:
        task_pool[user_id] = {"status": "processing", "result": ""}

    # 未配置 Cloudflare 凭据时直接报错，避免发出注定失败的请求
    if not CF_ACCOUNT_ID or not CF_API_TOKEN:
        with pool_lock:
            task_pool[user_id]["result"] = "出图失败: 未配置 CF_ACCOUNT_ID / CF_API_TOKEN 环境变量"
            task_pool[user_id]["status"] = "error"
        return

    ai_url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-2-klein-4b"
    headers = {"Authorization": f"Bearer {CF_API_TOKEN}"}

    max_retries = 2  # 设置最多请求 2 次（1 次正常请求 + 超时后重试 1 次；非超时错误不重试）

    for attempt in range(max_retries):
        try:
            payload = {
                "prompt": (None, prompt)  # (文件名/字段名, 内容)
            }

            res = requests.post(ai_url, headers=headers, files=payload, timeout=240)

            if res.status_code == 200:
                image_filename = f"{uuid.uuid4().hex}.png"
                image_path = os.path.join("static", image_filename)

                # 防御性解析：处理 CF 可能返回 base64 JSON 的情况
                content_type = res.headers.get("Content-Type", "")
                if "application/json" in content_type:
                    data = res.json()
                    if "result" in data and "image" in data["result"]:
                        img_bytes = base64.b64decode(data["result"]["image"])
                        with open(image_path, "wb") as f:
                            f.write(img_bytes)
                    else:
                        raise Exception("未知的JSON图像返回结构")
                else:
                    # 正常的二进制流直接写入
                    with open(image_path, "wb") as f:
                        f.write(res.content)

                with pool_lock:
                    task_pool[user_id]["result"] = image_filename
                    task_pool[user_id]["status"] = "done_image"

                break  # 【关键】成功拿到图片，直接跳出重试循环

            else:
                # Cloudflare 返回了 5xx 或 4xx 错误
                raise Exception(f"HTTP {res.status_code}: {res.text}")

        except requests.exceptions.ReadTimeout:
            print(f"⚠️第 {attempt + 1} 次画图请求 Cloudflare 超时，正在准备重试...")
            if attempt == max_retries - 1:  # 如果已经是最后一次尝试，妥协报错
                with pool_lock:
                    task_pool[user_id]["result"] = "云端 GPU 算力排队严重或生成时间过长，触发了超时限制，请稍后再试。"
                    task_pool[user_id]["status"] = "error"

        except Exception as e:
            error_msg = str(e)
            print(f"画图请求异常: {error_msg}")
            with pool_lock:
                task_pool[user_id]["result"] = f"出图失败: {error_msg}"
                task_pool[user_id]["status"] = "error"
            break  # 直接退出循环

# ==========================================
# 画图专用入口
# ==========================================
@app.route("/draw", methods=["POST"])
def draw_image():
    if not verify_auth():
        return jsonify({"msg": "error", "error": "Unauthorized"}), 401

    data = request.get_json()
    if not data:
        return jsonify({"msg": "error", "error": "Invalid JSON"}), 400

    user_id = data.get("user_id")
    prompt = data.get("prompt")

    if not user_id or not prompt:
        return jsonify({"msg": "error", "error": "Missing params"}), 400

    thread = threading.Thread(target=generate_image, args=(user_id, prompt), daemon=True)
    thread.start()
    return jsonify({"msg": "ok"})

# ==========================================
# AI 缓冲代理 API 路由
# ==========================================
@app.route("/ask", methods=["POST"])
def ask_question():
    if not verify_auth():
        return jsonify({"msg": "error", "error": "Unauthorized"}), 401

    data = request.get_json()
    if not data:
        return jsonify({"msg": "error", "error": "Invalid JSON"}), 400

    user_id = data.get("user_id")
    text = data.get("text")

    if not user_id or not text:
        return jsonify({"msg": "error", "error": "Missing user_id or text"}), 400

    thread = threading.Thread(target=fetch_llm, args=(user_id, text), daemon=True)
    thread.start()

    return jsonify({"msg": "ok"})

# 取件路由增加对图片的特殊分发处理
@app.route("/get_result", methods=["GET"])
def get_result():
    if not verify_auth():
        return jsonify({"status": "error", "data": "Unauthorized"}), 401

    user_id = request.args.get("user_id")
    if not user_id:
        return jsonify({"status": "error", "data": "Missing user_id"}), 400

    with pool_lock:
        task = task_pool.get(user_id)
        if task is None:
            return jsonify({"status": "idle", "data": "当前没有正在处理的问题，请先发送『ai 问题』（ai后面有空格）进行提问。"})

        if task["status"] == "processing":
            return jsonify({"status": "processing", "data": "模型还在疯狂输出中，请稍后再次发送『ai 取件』（ai后面有空格）..."})

        if task["status"] == "done_image":
            # 拿到刚才生成的文件名后即可销毁任务
            image_filename = task["result"]
            del task_pool[user_id]
            return jsonify({"status": "done_image", "data": image_filename})

        # done / error 两种状态都走分段下发逻辑
        res = task["result"]

        if len(res) <= REPLY_CHUNK_SIZE:
            # 如果字数不超限，一次性发完并彻底销毁任务
            del task_pool[user_id]
            return jsonify({"status": "done", "data": res})

        # 调用智能断句函数，截取到标点符号处，发给用户
        split_index = find_smart_split_index(res, REPLY_CHUNK_SIZE)
        chunk = res[:split_index].strip()
        remaining = res[split_index:].strip()

        if not remaining:
            # 剩余内容去掉首尾空白后已为空，直接结案，避免下一次取件返回空消息
            del task_pool[user_id]
            return jsonify({"status": "done", "data": chunk})

        # 把剩下的内容重新存回任务池，等待用户下一次取件
        task["result"] = remaining
        return jsonify({
            "status": "done",
            "data": chunk + "\n\n...(字数超限，请再次发送『ai 取件』（ai后面有空格）获取剩余内容)"
        })

    # 兜底：任务状态异常时不应让接口返回空响应
    return jsonify({"status": "idle", "data": "当前没有正在处理的问题，请先发送『ai 问题』（ai后面有空格）进行提问。"})

@app.route("/clear", methods=["POST"])
def clear_history():
    if not verify_auth():
        return jsonify({"msg": "error", "error": "Unauthorized"}), 401

    data = request.get_json()
    user_id = data.get("user_id") if data else None
    if not user_id:
        return jsonify({"msg": "error", "error": "Missing user_id"}), 400

    with pool_lock:
        if user_id in history_pool:
            del history_pool[user_id]
        if user_id in task_pool:
            del task_pool[user_id]

    return jsonify({"msg": "ok"})

# ==========================================
# 原有的 ASCII Bear 路由
# ==========================================
def _relative_luminance(hex_color):
    """计算 WCAG 相对亮度，用于保证文字与背景的对比度"""
    def channel(c):
        c /= 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)

# 首页背景色 #f5f5f5 的 WCAG 相对亮度（预先算好，避免每次请求重复计算）
rel_lum_bg = _relative_luminance("#f5f5f5")

def random_bear_color():
    """随机生成一个在浅色背景 (#f5f5f5) 上始终清晰可读的颜色

    旧实现 random.randint(0, 0xFFFFFF) 有小概率抽出接近背景色的过浅颜色，
    导致小熊几乎不可见。这里改为随机色相 + 饱和度，再按 WCAG 相对亮度
    逐级下调亮度，保证与背景的对比度不低于 3:1（大号文本 AA 级）。
    """
    hue = random.random()
    saturation = random.uniform(0.5, 0.9)
    # 背景亮度约 0.914；对比度 ≥ 3:1 要求前景亮度 ≤ 约 0.27
    max_luminance = (rel_lum_bg + 0.05) / 3 - 0.05
    lightness = 0.55
    hex_color = "#000000"
    while lightness > 0.1:
        r, g, b = colorsys.hls_to_rgb(hue, lightness, saturation)
        hex_color = '#%02x%02x%02x' % (round(r * 255), round(g * 255), round(b * 255))
        if _relative_luminance(hex_color) <= max_luminance:
            return hex_color
        lightness -= 0.05
    return hex_color  # 极端情况下的兜底值（亮度已降至很低，必然可读）

@app.route("/")
def index():
    return render_template("index.html", random_color=random_bear_color())

@app.route("/bear.txt")
def bear():
    return render_template("bear.txt", random_color=random_bear_color())

if __name__ == "__main__":
    print("Server started on port 5000 using Waitress...")
    # 配置 threads=10，确保有充足的原生线程池来处理高并发请求
    serve(app, host="0.0.0.0", port=5000, threads=10)
