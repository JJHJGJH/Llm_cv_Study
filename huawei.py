import os
import json
import openai
from typing import List, Dict, Any

# ================= 配置 =================
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
API_BASE = "https://api.deepseek.com"

client = openai.OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=API_BASE,
)

# ================= 工具定义 =================
def get_weather(city: str) -> str:
    """获取指定城市的天气（模拟）"""
    weather_data = {
        "北京": "晴朗，25°C，湿度45%",
        "上海": "多云，28°C，湿度70%",
        "广州": "雷阵雨，30°C，湿度85%",
        "深圳": "晴天，32°C，湿度60%",
        "杭州": "小雨，22°C，湿度80%",
    }
    return weather_data.get(city, f"未找到 {city} 的天气信息，请尝试北京、上海、广州、深圳、杭州。")

def calculate(expression: str) -> str:
    """计算数学表达式，返回字符串结果"""
    try:
        # 安全检查：只允许数字、运算符、括号和小数点
        allowed = {"+", "-", "*", "/", "(", ")", " ", ".", "0","1","2","3","4","5","6","7","8","9"}
        if not all(ch in allowed for ch in expression):
            return "错误：表达式包含不允许的字符，仅支持加减乘除和括号。"
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except ZeroDivisionError:
        return "错误：除数不能为零"
    except Exception as e:
        return f"计算错误：{e}"

# 工具模式描述（用于 API）
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的当前天气情况",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如：北京",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式，支持加减乘除和括号",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，例如：'2 + 3 * 4' 或 '(10-2)/4'",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]

available_functions = {
    "get_weather": get_weather,
    "calculate": calculate,
}

# ================= 智能体对话核心 =================
def agent_step(messages: List[Dict[str, Any]]) -> tuple[str, List[Dict[str, Any]]]:
    """
    执行一步智能体推理：发送消息给 DeepSeek，处理可能的工具调用，返回最终回复文本和更新后的消息列表。
    如果一步内需要多次工具调用（模型可能一次返回多个 tool_calls），此函数会循环处理直到生成最终文本。
    """
    # 复制一份消息，避免直接修改原列表（但为了简便，我们直接修改传入的列表并返回）
    while True:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        assistant_message = response.choices[0].message
        messages.append(assistant_message)

        # 如果没有工具调用，返回助手的文本回复
        if not assistant_message.tool_calls:
            return assistant_message.content or "", messages

        # 处理所有工具调用
        for tool_call in assistant_message.tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            if function_name in available_functions:
                result = available_functions[function_name](**function_args)
            else:
                result = f"错误：未定义函数 {function_name}"
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })
        # 循环继续，模型会基于工具结果生成最终回复或再次调用工具

def chat_loop():
    """启动交互式对话循环"""
    print("🤖 DeepSeek 智能体已启动（支持天气查询、数学计算等）")
    print("💡 提示：输入 'exit' 或 'quit' 退出对话，输入 'clear' 清空对话历史")
    print("-" * 50)

    # 初始化对话历史（系统消息固定）
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": "你是一个有用的助手，可以调用工具来帮助用户解决问题。你可以查询天气、计算数学表达式等。"}
    ]

    while True:
        user_input = input("\n👤 你: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit"]:
            print("👋 再见！")
            break
        if user_input.lower() == "clear":
            messages = [
                {"role": "system", "content": "你是一个有用的助手，可以调用工具来帮助用户解决问题。你可以查询天气、计算数学表达式等。"}
            ]
            print("✅ 对话历史已清空")
            continue

        # 将用户消息加入历史
        messages.append({"role": "user", "content": user_input})

        try:
            # 运行智能体一步（可能多次工具调用）
            reply, messages = agent_step(messages)
            print(f"🤖 助手: {reply}")
        except Exception as e:
            print(f"❌ 发生错误: {e}")
            # 错误时移除刚才添加的用户消息，避免历史污染（可选）
            messages.pop()
            continue

# ================= 主程序 =================
if __name__ == "__main__":
    chat_loop()