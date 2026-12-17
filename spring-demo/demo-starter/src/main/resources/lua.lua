require("table")
require("math")

-- 打印 str 到输出，str 必须可以被转换为字符串
function print(str)
    '<native>'
end

-- 时间尺度，值为页面下发任务时使用的实际尺度
timeType="day"

-- 获取 measKey 对应的值，默认情况下所有输入会自动获取一次值并设置到 argN
function getData(measKey)
    '<native>'
end

-- 当公式有 inKeyN 参数时，脚本里会有对应的 argN 值
arg0=0.0

-- 当公式有 inKeyN 参数时，脚本里会有对应的 measN 值
meas0='10001_0001'

-- 脚本必须有且只有一个返回值，返回值类型必须为 number，用于写入 outKey
return 0.0
