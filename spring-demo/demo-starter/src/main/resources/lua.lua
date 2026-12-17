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

---@type number 当公式有 inKeyN 参数时，脚本里会有对应的 argN 值
--- 当测点来自其他系统时，需要使用自定义函数取值，没有 argN 变量
arg0 = 0.0

---@type string 当公式有 inKeyN 参数时，脚本里会有对应的 measN 值
meas0 = '10001_0001'

---@return 当脚本有且只有一个返回值时，且返回值类型为 number 时，值会自动写入 outKey
return 0.0
