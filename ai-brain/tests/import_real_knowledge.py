"""
安全导入真实知识：扫描 → 脱敏 → 复制到知识库 → 向量化

- workflow.json 中的 API Key / Telegram chatId 会被替换为 [REDACTED]
- README.md 等纯文本直接导入
- 原有文件不变（只读扫描，脱敏后存到 data/imported/）
"""
import json, os, re, shutil

src = r"d:\trae CN\douyin\ren-ai-lab-temp"
dst_base = r"d:\trae CN\douyin\xingbo-ai-brain\data\imported"

# 清空旧的 imported 目录
if os.path.exists(dst_base):
    shutil.rmtree(dst_base)

def sanitize_text(text: str) -> str:
    """脱敏文本中的敏感信息"""
    # DeepSeek API Key: sk-xxxx...
    text = re.sub(r'sk-[a-zA-Z0-9]{20,}', '[REDACTED_DEEPSEEK_KEY]', text)
    # Authorization Bearer sk-xxx
    text = re.sub(r'Bearer\s+\[REDACTED_DEEPSEEK_KEY\]', 'Bearer $env.DEEPSEEK_API_KEY', text)
    # Telegram chatId 长数字
    text = re.sub(r'"chatId":\s*"-?\d{6,}"', '"chatId": "[REDACTED_TELEGRAM_ID]"', text)
    # Lark webhook
    text = re.sub(r'https://open\.feishu\.cn/open-apis/bot/v2/hook/[a-f0-9]{10,}', 
                  '[REDACTED_LARK_WEBHOOK]', text)
    # SMTP 密码
    text = re.sub(r'"password":\s*"[^"]{5,}"', '"password": "[REDACTED_PASSWORD]"', text)
    return text

results = []

# ===== 1. ren-ai-lab 仓库文件 =====
print("📂 扫描 ren-ai-lab 仓库...")
knowledge_files = [
    "README.md",
    "demo/README.md", 
    "demo/business-radar/workflow.json",
    "demo/okx-ai-monitor/README.md",
    "demo/okx-ai-monitor/workflow.json",
]

for f in knowledge_files:
    src_path = os.path.join(src, f)
    if not os.path.exists(src_path):
        continue
    
    dst_path = os.path.join(dst_base, "ren-ai-lab", f)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    
    with open(src_path, "r", encoding="utf-8") as fp:
        content = fp.read()
    
    # 脱敏
    original = content
    content = sanitize_text(content)
    redacted = (content != original)
    
    with open(dst_path, "w", encoding="utf-8") as fp:
        fp.write(content)
    
    size = len(content)
    status = "🔒 已脱敏" if redacted else "✅ 原样"
    print(f"   {status} ({size}B) → data/imported/ren-ai-lab/{f}")
    results.append(("ren-ai-lab/" + f, redacted))

print(f"\n📊 导入计划：{len(results)} 个文件")
print("   - 已脱敏: ", sum(1 for _, r in results if r))
print("   - 原样:   ", sum(1 for _, r in results if not r))
print("\n🚀 下一步：python -m ingest.main --sources data/imported --clear-first")
