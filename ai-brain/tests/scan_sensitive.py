"""安全检查 + 导入真实知识"""
import json, os, re

repo = r"d:\trae CN\douyin\ren-ai-lab-temp"
brain = r"d:\trae CN\douyin\xingbo-ai-brain"

# 1. 检查 workflow.json 敏感信息
for wf in ["demo/business-radar/workflow.json", "demo/okx-ai-monitor/workflow.json"]:
    path = os.path.join(repo, wf)
    if not os.path.exists(path):
        continue
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    
    # 找 API Key 模式
    key_pattern = re.compile(r'sk-[a-zA-Z0-9]{20,}')
    matches = key_pattern.findall(content)
    
    # 找 Authorization Bearer
    auth_pattern = re.compile(r'"Bearer sk-[a-zA-Z0-9]+"')
    auth_matches = auth_pattern.findall(content)
    
    # 找 Telegram chatId
    tg_pattern = re.compile(r'"chatId":\s*"-?\d+"')
    tg_matches = tg_pattern.findall(content)
    
    print(f"\n🔍 {wf}:")
    print(f"   长度: {len(content)} bytes")
    print(f"   疑似 API Key: {len(matches)} 处")
    if matches:
        for m in matches:
            print(f"     ⚠️  {m[:15]}...{m[-4:]}")
    print(f"   Authorization Bearer: {len(auth_matches)} 处")
    print(f"   Telegram chatId: {len(tg_matches)} 处")
    
    # 建议：替换为环境变量占位符
    if matches or auth_matches:
        print(f"   🛡️  建议：导入前将 Key 替换为 $env.DEEPSEEK_API_KEY")
