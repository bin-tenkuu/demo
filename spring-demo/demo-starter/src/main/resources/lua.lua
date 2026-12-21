---@meta
-- ============================================
-- 前置声明文件：仅用于检查器识别 native API
-- 不参与实际运行
-- ============================================

-- 脚本中唯一可以使用的官方库
require("table")
require("math")

--- 打印 str 到输出，str 必须可以被转换为字符串
--- @param str 需要打印的文本
function print(str)
end
--- 返回是否还需要运行，仅用于 java 停止 lua 脚本运行
--- @return true-默认，正在运行
function isRunning()
    return true
end


---@type string 时间尺度，值为页面下发任务时使用的实际尺度
timeType = "day"

---@type string 标准 ISO 格式化时间
datetime = "2026-01-01T00:00"
--- 拆分日期
date = { year = 2026, month = 1, day = 1 }
--- 拆分时间
time = { hour = 0, minute = 0, second = 0 }

--- 获取 measKey 对应的值，默认情况下所有输入会自动获取一次值并设置到 argN
---@param measKey string 需要取值的 measKey
---@return string 返回 number
function getData(measKey)
    return 0.0
end
--- 获取 measKey 对应的值，osp测点专用，输入校验在绑定时自行确认
---@param measKey string 需要取值的 measKey
---@return string 返回 number
function getData_osp(measKey)
    return 0.0
end

---@type string lua脚本执行结束后保存结果的测点id
measOut = '10001_0001'
---@type number 当公式有 argN 参数时，脚本里会有对应的原始值
arg0 = '10001_0001'
---@type number 当公式的 typeN = 0|2 时，脚本里会自动读取对应的值/转换对应的值，否则不存在这个变量
value0 = 0.0
---@return 当脚本有且只有一个返回值时，且返回值类型为 number 时，值会自动写入 outKey
return 0.0
