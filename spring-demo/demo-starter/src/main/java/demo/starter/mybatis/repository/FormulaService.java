package demo.starter.mybatis.repository;

import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import demo.core.enums.TimeType;
import demo.core.util.Threads;
import demo.starter.mybatis.entity.DefineFormula;
import demo.starter.mybatis.entity.DefineFormulaArg;
import demo.starter.mybatis.entity.DefineMeas;
import demo.starter.mybatis.entity.TimedMeasValue;
import demo.starter.mybatis.mapper.DefineFormulaArgMapper;
import demo.starter.mybatis.mapper.DefineFormulaMapper;
import demo.starter.mybatis.mapper.DefineMeasMapper;
import demo.starter.mybatis.model.FormulaGraph;
import demo.starter.util.LuaUtil;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.jetbrains.annotations.NotNull;
import org.springframework.beans.factory.InitializingBean;
import org.springframework.stereotype.Service;
import party.iroiro.luajava.JFunction;
import party.iroiro.luajava.Lua;
import party.iroiro.luajava.LuaException;
import party.iroiro.luajava.luajit.LuaJit;
import party.iroiro.luajava.value.LuaValue;

import java.time.LocalDateTime;
import java.util.*;
import java.util.concurrent.*;
import java.util.function.Function;

/**
 * @author bin
 * @since 2026/12/16
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class FormulaService implements InitializingBean {
    private final Map<TimeType, Map<String, DefineMeas>> measMap = new ConcurrentHashMap<>();

    private final DefineMeasMapper measMapper;
    private final DefineFormulaMapper formulaMapper;
    private final DefineFormulaArgMapper formulaArgMapper;

    @Override
    public void afterPropertiesSet() {
        measMapper.selectAll(context -> putMeas(context.getResultObject()));
    }

    public void putMeas(DefineMeas meas) {
        if (meas == null) {
            return;
        }
        measMap.computeIfAbsent(meas.getTimeType(), k -> new ConcurrentHashMap<>())
                .put(meas.getMeasKey(), meas);
    }

    public FormulaGraph buildGraph(TimeType timeType) {
        var formulas = toMap(formulaMapper.selectList(null), DefineFormula::getId);
        var formulaArgs = formulaArgMapper.listByKey(null, timeType, null);

        var nodes = new ArrayList<FormulaGraph.Node>(formulaArgs.size());
        // outKey 在定义阶段保证唯一，因此一个 outKey 只对应一个公式节点
        var producers = new HashMap<String, String>(formulaArgs.size());
        for (var arg : formulaArgs) {
            var formula = formulas.get(arg.getFormulaId());
            if (formula == null) {
                continue;
            }
            int argCount = formula.getArgCount();
            // 只保留类型为测温点 Key 的输入参数
            var inKeys = new ArrayList<String>();
            for (int i = 0; i < argCount; i++) {
                if (formula.getType(i) != DefineFormula.TYPE_MEAS_KEY) {
                    continue;
                }
                var inKey = arg.getInKey(i);
                inKeys.add(inKey == null || inKey.isBlank() ? null : inKey);
            }
            var nodeId = "formula-" + arg.getId();
            nodes.add(new FormulaGraph.Node(
                    nodeId,
                    formula.getId(),
                    arg.getId(),
                    formula.getDescription(),
                    argCount,
                    arg.getOutKey(),
                    inKeys
            ));
            producers.put(arg.getOutKey(), nodeId);
        }

        // 公式输出 Key 与其它公式输入 Key 相同则建立依赖连线
        var edges = new ArrayList<FormulaGraph.Edge>();
        for (var node : nodes) {
            var inKeys = node.inKeys();
            for (int i = 0; i < inKeys.size(); i++) {
                var key = inKeys.get(i);
                if (key == null) {
                    continue;
                }
                var fromId = producers.get(key);
                if (fromId == null || fromId.equals(node.id())) {
                    continue;
                }
                edges.add(new FormulaGraph.Edge(fromId, node.id(), key, i));
            }
        }

        return new FormulaGraph(nodes, edges);
    }

    public DefineMeas findDefine(String measKey, TimeType timeType) {
        var map = measMap.get(timeType);
        if (map != null) {
            return map.get(measKey);
        }
        var meas = measMapper.selectByIdAndType(measKey, timeType);
        putMeas(meas);
        return meas;
    }

    @NotNull
    public TimedMeasValue getByTime(String measKey, TimeType timeType, LocalDateTime time) {
        var value = new TimedMeasValue();
        var meas = findDefine(measKey, timeType);
        if (meas != null) {
            var column = new StringBuilder();
            var qw = new QueryWrapper<TimedMeasValue>();
            var timeName = meas.getHistoryTimeName();
            column.append(timeName).append(" as time");
            qw.eq(timeName, time);
            buildColumnWhere(meas, column, qw);
            var measValues = measMapper.listTimedMeasValueSql(meas.getHistoryTableName(), column.toString(), qw);
            if (measValues != null && !measValues.isEmpty()) {
                value = measValues.get(0);
            }
        }
        return value;
    }

    public Map<LocalDateTime, TimedMeasValue> getByTime(DefineMeas meas, LocalDateTime start, LocalDateTime end) {
        var column = new StringBuilder();
        var qw = new QueryWrapper<TimedMeasValue>();
        var timeName = meas.getHistoryTimeName();
        column.append(timeName).append(" as time");
        qw.ge(timeName, start).lt(timeName, end);
        buildColumnWhere(meas, column, qw);
        var measValues = measMapper.listTimedMeasValueSql(meas.getHistoryTableName(), column.toString(), qw);
        if (measValues == null || measValues.isEmpty()) {
            return Map.of();
        }
        return toMap(measValues, TimedMeasValue::getTime);
    }

    public void setByTime(String measKey, TimeType timeType, LocalDateTime time, double value, int quality) {
        var meas = findDefine(measKey, timeType);
        if (meas != null) {
            measMapper.insertTimedMeasValueSql(meas, time);
            measMapper.updateTimedMeasValueSql(meas, time, value, quality);
        }
    }

    public String runLuaAll(LocalDateTime time, TimeType timeType, Map<String, Double> valueMap) {
        var cache = new Cache();
        var sb = new StringBuilder();
        var futureMap = new HashMap<Long, CompletableFuture<?>>();
        var taskMap = new HashMap<Long, RunTask>();
        var runTasks = new ArrayList<RunTask>();
        // 同一个测试只会有一个公式产出，由配置时保证没有重复的 outKey
        var inKeyMap = new HashMap<String, Set<RunTask>>();
        try {
            Map<Long, DefineFormula> formulaMap = toMap(formulaMapper.selectList(null), DefineFormula::getId);
            var formulaArgs = formulaArgMapper.listByKey(null, timeType, null);

            for (var formulaArg : formulaArgs) {
                var formula = formulaMap.get(formulaArg.getFormulaId());
                var task = handleArg(formula, formulaArg, cache);
                if (task == null) {
                    continue;
                }
                for (var inKey : task.inKeys) {
                    inKeyMap.computeIfAbsent(inKey, k -> new HashSet<>()).add(task);
                }
                var argId = task.formulaArg.getId();
                taskMap.put(argId, task);
                if (task.inKeys.isEmpty()) {
                    // 输入已经准备好的公式
                    runTasks.add(task);
                }
            }
            var queue = new LinkedBlockingQueue<Long>();
            for (var task : runTasks) {
                runTask(time, task, futureMap, queue);
            }
            while (!futureMap.isEmpty()) {
                var argId = queue.take();
                var runTask = taskMap.remove(argId);
                var formulaArg = runTask.formulaArg;
                String message;
                {
                    var future = futureMap.remove(argId);
                    try {
                        future.get();
                        message = null;
                    } catch (ExecutionException e) {
                        message = "运行出错：" + e.getMessage() + "\n";
                        log.warn("lua 运行出错", e);
                    }
                }
                sb.append(runTask.sb);
                var outKey = formulaArg.getOutKey();
                var taskSet = inKeyMap.remove(outKey);
                if (message != null) {
                    // 运行出错时取消后续公式的运行，对应的 task.inKeys 永远不为空
                    sb.append(message);
                    continue;
                }
                if (!runTask.running) {
                    // false 表示运行不成功，所以没有结果
                    continue;
                }
                if (taskSet == null || taskSet.isEmpty()) {
                    continue;
                }
                for (var task : taskSet) {
                    var inKeys = task.inKeys;
                    inKeys.remove(outKey);
                    if (inKeys.isEmpty()) {
                        runTask(time, task, futureMap, queue);
                    }
                }
            }
            // 输入输出成环时 || 输入测点没有对应输出时
            for (var task : taskMap.values()) {
                var id = task.formula.getId();
                var outKey = task.formulaArg.getOutKey();
                sb.append("跳过计算：").append(id).append("-").append(outKey).append("\n");
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            log.warn("运行中止", e);
            for (var value : taskMap.values()) {
                value.running = false;
            }
        }
        valueMap.putAll(cache);
        return sb.toString();
    }

    private void runTask(LocalDateTime time, RunTask task,
            Map<Long, CompletableFuture<?>> futureMap, Queue<Long> queue) {
        var argId = task.formulaArg.getId();
        var future = Threads.runAsync(() -> runLua(task, time))
                .orTimeout(10, TimeUnit.SECONDS)
                .whenComplete((r, e) -> {
                    if (e != null) {
                        task.running = false;
                    }
                    queue.add(argId);
                });
        futureMap.put(argId, future);
    }

    /// 当公式本身不需要输入或输入全部准备好时代表可以运行，则会返回 RunTask (!= null)
    private RunTask handleArg(DefineFormula formula, DefineFormulaArg formulaArg, Cache cache) {
        if (formula == null) {
            return null;
        }
        if (formulaArg.getOutKey() == null) {
            return null;
        }
        var task = newTask(formula, formulaArg, cache);
        var inKeys = task.inKeys;
        int argCount = formula.getArgCount();
        for (var i = 0; i < argCount; i++) {
            var inKey = formulaArg.getInKey(i);
            // 所有参数必须不为空，否则不进入计算
            if (inKey == null) {
                return null;
            }
            if (formula.getType(i) == DefineFormula.TYPE_MEAS_KEY) {
                inKeys.add(inKey);
            }
        }
        return task;
    }

    @RequiredArgsConstructor
    public static final class RunTask {
        public final DefineFormula formula;
        public final DefineFormulaArg formulaArg;
        public final Cache cache;
        private final Set<String> inKeys;
        public final StringBuilder sb;
        private volatile boolean running = true;

        @Override
        public int hashCode() {
            return Long.hashCode(formulaArg.getId());
        }

        @Override
        public boolean equals(Object obj) {
            return obj instanceof RunTask o && formulaArg.getId().equals(o.formulaArg.getId());
        }
    }

    public RunTask newTask(DefineFormula formula, DefineFormulaArg formulaArg) {
        return newTask(formula, formulaArg, new Cache());
    }

    private static RunTask newTask(DefineFormula formula, DefineFormulaArg formulaArg, Cache cache) {
        var task = new RunTask(formula, formulaArg, cache, new HashSet<>(), new StringBuilder());
        task.sb.append("\n").append(formula.getId()).append("-").append(formulaArg.getOutKey()).append(":\n");
        return task;
    }

    public static final class Cache extends ConcurrentHashMap<String, Double> {
    }

    public void runLua(RunTask task, LocalDateTime time) {
        var formula = task.formula;
        var formulaArg = task.formulaArg;
        var sb = task.sb;
        var timeType = formulaArg.getTimeType();
        var outKey = formulaArg.getOutKey();
        int argCount = formula.getArgCount();
        try (var L = createLua(time, timeType, task)) {
            LuaUtil.set(L, "measOut", outKey);
            for (var i = 0; i < argCount; i++) {
                var inKey = formulaArg.getInKey(i);
                var type = formula.getType(i);
                var argN = "arg" + i;
                switch (type) {
                    case DefineFormula.TYPE_MEAS_KEY -> {
                        LuaUtil.set(L, "arg" + i, inKey);
                        sb.append(argN).append(" = '").append(inKey).append("'");
                        if (inKey == null) {
                            // 所有参数必须不为空，否则不进入计算
                            sb.append(argN).append(" 绑定为空，跳过计算\n");
                            return;
                        }
                        // 可能会有部分测点未定义，但是有其他公式输出
                        var value = task.cache.get(inKey);
                        if (value == null) {
                            // 理论上所有 inKey 都在 cache 里，但是为了防止后续出现不在cache的情况，加上取值
                            var measValue = getByTime(inKey, timeType, time);
                            // Lua 中依次对应 arg0 ~ argN
                            value = measValue.getValue();
                        }
                        var name = "value" + i;
                        LuaUtil.set(L, name, value);
                        sb.append("; ").append(name).append(" = ").append(value);
                    }
                    case DefineFormula.TYPE_STRING -> {
                        LuaUtil.set(L, "arg" + i, inKey);
                        sb.append(argN).append(" = '").append(inKey).append("'");
                    }
                    case DefineFormula.TYPE_NUMBER -> {
                        var valueOf = Double.valueOf(inKey);
                        LuaUtil.set(L, "arg" + i, valueOf);
                        sb.append(argN).append(" = ").append(inKey);
                    }
                }
                sb.append("\n");
            }
            LuaValue[] values;
            try {
                values = L.eval(formula.getLuaScript());
            } catch (LuaException e) {
                task.running = false;
                sb.append("lua脚本运行出错：").append(e.getMessage());
                throw new RuntimeException("lua脚本运行出错", e);
            }
            if (!task.running) {
                // 外部修改状态跳过计算
                return;
            }
            if (values.length < 1) {
                task.running = false;
                sb.append("无返回值");
                return;
            }
            var luaValue = values[0];
            if (luaValue.type() == Lua.LuaType.NUMBER) {
                var value = luaValue.toNumber();
                // 可能会有部分测点未定义，但是有其他公式依赖
                task.cache.put(outKey, value);
                setByTime(outKey, timeType, time, value, 1);
                sb.append("return ").append(outKey).append(" = ").append(value).append("\n");
            } else {
                task.running = false;
                sb.append("返回值不是数字，跳过结果设置");
            }
        }
    }

    private static <K, V> Map<K, V> toMap(List<V> list, Function<V, K> mapper) {
        var map = new HashMap<K, V>();
        for (var v : list) {
            map.put(mapper.apply(v), v);
        }
        return map;
    }

    private static void buildColumnWhere(DefineMeas define, StringBuilder column, QueryWrapper<TimedMeasValue> qw) {
        var idName = define.getHistoryIdName();
        if (idName != null) {
            column.append(",").append(idName).append(" as id");
            qw.eq(idName, define.getMeasKey());
        }
        column.append(",").append(define.getHistoryValueName()).append(" as value");
        var qualityName = define.getHistoryQualityName();
        if (qualityName != null) {
            column.append(", ").append(qualityName).append(" as quality");
        }
    }

    private Lua createLua(LocalDateTime time, TimeType timeType, RunTask task) {
        var L = new LuaJit();
        L.openLibrary("table");
        L.openLibrary("math");
        L.openLibrary("debug");

        LuaUtil.set(L, "print", (JFunction) l -> {
            task.sb.append(l.get()).append("\n");
            return 0;
        });
        LuaUtil.set(L, "isRunning", (JFunction) l -> {
            l.push(task.running);
            return 1;
        });
        LuaUtil.set(L, "timeType", timeType.name());
        LuaUtil.set(L, "datetime", time.toString());
        LuaUtil.set(L, "date", Map.of(
                "year", time.getYear(),
                "month", time.getMonthValue(),
                "day", time.getDayOfMonth()
        ));
        LuaUtil.set(L, "time", Map.of(
                "hour", time.getHour(),
                "minute", time.getMinute(),
                "second", time.getSecond()
        ));

        var map = new HashMap<String, JFunction>();
        map.put("getNegative", l -> {
            var value = l.get().toNumber();
            L.push(value > 0 ? 0.0 : -value);
            return 1;
        });
        map.put("getPositive", l -> {
            var value = l.get().toNumber();
            L.push(value > 0 ? value : 0.0);
            return 1;
        });
        LuaUtil.set(L, "double", map);
        LuaUtil.set(L, "getData", (JFunction) l -> {
            var measKey = l.get().toString();
            var value = task.cache.get(measKey);
            if (value == null) {
                // 默认情况下应该所有程序都会有
                var measValue = getByTime(measKey, timeType, time);
                value = measValue.getValue();
                task.cache.put(measKey, value);
            }
            l.push(value);
            return 1;
        });
        LuaUtil.set(L, "getData_osp", (JFunction) l -> {
            var measKey = l.get();
            l.load("local x = ...;print('getData_osp: ' .. x)");
            l.push(measKey);
            l.pCall(1, 0);
            // TODO:其他系统的取值方法
            l.push(1.0);
            return 1;
        });
        // language=lua
        var hookScript = """
                    local function runningHook()
                        if not isRunning() then
                            error("Script not running")
                        end
                    end
                    -- 每执行 1000 条 Lua 指令检查一次，数值可根据性能调整
                    debug.sethook(runningHook, "", 1000)
                    debug = nil
                """;
        L.run(hookScript);

        return L;
    }

}
