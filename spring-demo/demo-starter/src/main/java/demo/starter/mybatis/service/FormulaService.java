package demo.starter.mybatis.service;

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
import demo.starter.mybatis.service.lua.LuaCache;
import demo.starter.mybatis.service.lua.LuaContext;
import demo.starter.mybatis.service.lua.LuaFormulaParam;
import demo.starter.util.LuaUtil;
import demo.starter.util.SortedLongSet;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.jetbrains.annotations.NotNull;
import org.jetbrains.annotations.Nullable;
import org.springframework.beans.factory.InitializingBean;
import org.springframework.stereotype.Service;
import party.iroiro.luajava.JFunction;
import party.iroiro.luajava.Lua;
import party.iroiro.luajava.LuaException;
import party.iroiro.luajava.luajit.LuaJit;
import party.iroiro.luajava.value.LuaValue;

import java.nio.ByteBuffer;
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
    /// formula -> fn字节码缓存
    private static final ConcurrentHashMap<Long, byte[]> fnCache = new ConcurrentHashMap<>();
    private static final HashMap<Long, DefineFormula> formulaCache = new HashMap<>();

    private final Map<String, Map<TimeType, DefineMeas>> measMap = new HashMap<>();

    private final DefineMeasMapper measMapper;
    private final DefineFormulaMapper formulaMapper;
    private final DefineFormulaArgMapper formulaArgMapper;

    @Override
    public void afterPropertiesSet() {
        measMapper.selectAll(context -> putMeas(context.getResultObject()));
        formulaMapper.selectList(null, context -> putFormula(context.getResultObject()));
    }

    public void putMeas(DefineMeas meas) {
        if (meas == null) {
            return;
        }
        measMap.computeIfAbsent(meas.getMeasKey(), k -> new EnumMap<>(TimeType.class))
                .put(meas.getTimeType(), meas);
    }

    public void clearMeas(DefineMeas meas) {
        var map = measMap.get(meas.getMeasKey());
        if (map == null || map.isEmpty()) {
            return;
        }
        map.remove(meas.getTimeType());
    }

    public DefineMeas findMeas(String measKey, TimeType timeType) {
        var map = measMap.get(measKey);
        if (map != null) {
            return map.get(timeType);
        }
        var meas = measMapper.selectByIdAndType(measKey, timeType);
        putMeas(meas);
        return meas;
    }

    public void clearFormula(Long formulaId) {
        formulaCache.remove(formulaId);
        fnCache.remove(formulaId);
    }

    public void putFormula(DefineFormula formula) {
        var formulaId = formula.getId();
        formulaCache.put(formulaId, formula);
        fnCache.remove(formulaId);
    }

    public static void loadLuaFn(Lua L, DefineFormula formula) {
        var formulaId = formula.getId();
        var bytes = fnCache.get(formulaId);
        if (bytes == null) {
            L.load(formula.getLuaScript());
            var byteBuffer = L.dump();
            if (byteBuffer == null) {
                return;
            }
            var dup = byteBuffer.duplicate();
            bytes = new byte[dup.remaining()];
            dup.get(bytes);
            fnCache.putIfAbsent(formulaId, bytes);
        } else {
            var buffer = ByteBuffer.allocateDirect(bytes.length);
            buffer.put(bytes).flip();
            L.load(buffer, "formula-" + formulaId);
        }
    }

    public FormulaGraph buildGraph(TimeType timeType) {
        var formulaArgs = formulaArgMapper.listByKey(null, timeType, null);

        var nodes = new ArrayList<FormulaGraph.Node>(formulaArgs.size());
        // outKey 在定义阶段保证唯一，因此一个 outKey 只对应一个公式节点
        var producers = new HashMap<String, String>(formulaArgs.size());
        for (var arg : formulaArgs) {
            var formula = formulaCache.get(arg.getFormulaId());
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

    @NotNull
    public TimedMeasValue getByTime(String measKey, TimeType timeType, LocalDateTime time) {
        var value = new TimedMeasValue();
        var meas = findMeas(measKey, timeType);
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
        var meas = findMeas(measKey, timeType);
        if (meas == null
                || meas.getHistoryTableName() == null
                || meas.getHistoryValueName() == null
                || meas.getHistoryTimeName() == null
        ) {
            // 有点点没有配置历史表，就可以当作辅助点来用
            return;
        }
        Threads.execute(() -> {
            measMapper.insertTimedMeasValueSql(meas, time);
            measMapper.updateTimedMeasValueSql(meas, time, value, quality);
        });
    }

    public LuaCache runLuaOne(LocalDateTime time, Long argId) {
        var cache = new LuaCache(false);
        var sb = cache.log;
        var futureMap = new HashMap<Long, CompletableFuture<Double>>();
        var formulaArg = formulaArgMapper.selectById(argId);
        var formula = formulaCache.get(formulaArg.getFormulaId());
        var task = handleArg(formula, formulaArg, cache);
        if (task == null) {
            return cache;
        }
        var queue = new LinkedBlockingQueue<Long>();
        runTask(time, task, futureMap, queue, null);
        try {
            waitFuture(futureMap.remove(argId));
            sb.append(task.sb);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            log.warn("运行中止", e);
        }
        return cache;
    }

    public LuaCache runLuaParam(LuaFormulaParam param) {
        var time = param.getTime();
        var timeType = param.getTimeType();
        var saveData = param.isSaveData();
        var skipFormulas = new SortedLongSet(param.getSkipFormulaIds());
        var cache = new LuaCache(saveData);
        var taskMap = new HashMap<Long, LuaContext>();
        var runTasks = new ArrayList<LuaContext>();
        // 同一个测试只会有一个公式产出，由配置时保证没有重复的 outKey
        var inKeyMap = new HashMap<String, Set<LuaContext>>();

        var formulaArgs = formulaArgMapper.listByKey(null, timeType, null);

        for (var formulaArg1 : formulaArgs) {
            var formula = formulaCache.get(formulaArg1.getFormulaId());
            var task1 = handleArg(formula, formulaArg1, cache);
            if (task1 == null) {
                continue;
            }
            for (var inKey : task1.inKeys) {
                inKeyMap.computeIfAbsent(inKey, k -> new HashSet<>()).add(task1);
            }
            var argId1 = task1.formulaArg.getId();
            taskMap.put(argId1, task1);
            if (task1.inKeys.isEmpty()) {
                // 输入已经准备好的公式
                runTasks.add(task1);
            }
        }
        var futureMap = new HashMap<Long, CompletableFuture<Double>>();
        var queue = new LinkedBlockingQueue<Long>();
        for (var task : runTasks) {
            runTask(time, task, futureMap, queue, skipFormulas);
        }
        try {
            var log = cache.log;
            while (!futureMap.isEmpty()) {
                var argId = queue.take();
                var runTask = taskMap.remove(argId);
                var formulaArg = runTask.formulaArg;
                var value = waitFuture(futureMap.remove(argId));
                if (!skipFormulas.contains(formulaArg.getFormulaId())) {
                    log.append(runTask.sb);
                }
                if (value == null) {
                    cache.putResult(formulaArg.getId(), false);
                    continue;
                }
                cache.putResult(formulaArg.getId(), true);
                var outKey = formulaArg.getOutKey();
                if (cache.saveData) {
                    var future = Threads.submit(() -> setByTime(outKey, timeType, time, value, 1));
                    cache.waitList.add(future);
                }
                var taskSet = inKeyMap.remove(outKey);
                if (taskSet == null || taskSet.isEmpty()) {
                    continue;
                }
                for (var task : taskSet) {
                    var inKeys = task.inKeys;
                    inKeys.remove(outKey);
                    if (inKeys.isEmpty()) {
                        runTask(time, task, futureMap, queue, skipFormulas);
                    }
                }
            }
            // 输入输出成环时 || 输入测点没有对应输出时
            for (var task : taskMap.values()) {
                var id = task.formula.getId();
                var outKey = task.formulaArg.getOutKey();
                cache.log.append("跳过计算：").append(id).append("-").append(outKey).append("\n");
            }
            if (saveData) {
                Threads.waitList(cache.waitList);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            log.warn("运行中止", e);
            for (var value : taskMap.values()) {
                value.setRunning(false);
                cache.putResult(value.formulaArg.getId(), false);
            }
        }
        return cache;
    }

    private <T> T waitFuture(Future<T> future) throws InterruptedException {
        try {
            return future.get();
        } catch (ExecutionException ignored) {
            return null;
        }
    }

    private void runTask(LocalDateTime time, LuaContext task,
            Map<Long, CompletableFuture<Double>> futureMap, Queue<Long> queue, @Nullable SortedLongSet skipFormulas) {
        var formulaArg = task.formulaArg;
        var argId = formulaArg.getId();
        if (skipFormulas != null && skipFormulas.contains(argId)) {
            queue.add(argId);
            getByTime(formulaArg.getOutKey(), formulaArg.getTimeType(), time);
            futureMap.put(argId, CompletableFuture.completedFuture(null));
            return;
        }
        var future = Threads.supplyAsync(() -> runLua(task, time))
                .orTimeout(10, TimeUnit.SECONDS)
                .whenComplete((r, e) -> queue.add(argId));
        futureMap.put(argId, future);
    }

    /// 当公式本身不需要输入或输入全部准备好时代表可以运行，则会返回 RunTask (!= null)
    @Nullable
    private LuaContext handleArg(DefineFormula formula, DefineFormulaArg formulaArg, LuaCache cache) {
        if (formula == null) {
            return null;
        }
        if (formulaArg.getOutKey() == null) {
            return null;
        }
        var task = new LuaContext(formula, formulaArg, cache);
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

    private Double runLua(LuaContext task, LocalDateTime time) {
        // 这里可以考虑池化技术，节省每次计算新建 Lua 环境的开销
        try (var L = createLua(time, task)) {
            var formula = task.formula;
            var formulaArg = task.formulaArg;
            var sb = task.sb;
            var timeType = formulaArg.getTimeType();
            var outKey = formulaArg.getOutKey();
            int argCount = formula.getArgCount();
            LuaUtil.set(L, "measOut", outKey);
            sb.append("measOut = '").append(outKey).append("'\n");
            for (var i = 0; i < argCount; i++) {
                var inKey = formulaArg.getInKey(i);
                var type = formula.getType(i);
                var argN = "arg" + i;
                LuaUtil.set(L, argN, inKey);
                sb.append(argN).append(" = '").append(inKey).append("'");
                Double value;
                var valueN = "value" + i;
                switch (type) {
                    case DefineFormula.TYPE_MEAS_KEY -> {
                        if (inKey == null) {
                            // 所有参数必须不为空，否则不进入计算
                            sb.append(argN).append(" 绑定为空，跳过计算\n");
                            return null;
                        }
                        // 可能会有部分测点未定义，但是有其他公式输出
                        value = task.cache.getValue(inKey);
                        if (value == null) {
                            // 运行全部公式时所有 inKey 都在 cache 里，其他情况运行公式时在这里获取
                            var measValue = getByTime(inKey, timeType, time);
                            // Lua 中依次对应 arg0 ~ argN
                            value = measValue.getValue();
                        }
                    }
                    case DefineFormula.TYPE_NUMBER -> value = Double.valueOf(inKey);
                    default -> value = null;
                }
                LuaUtil.set(L, valueN, value);
                sb.append("; ").append(valueN).append(" = ").append(value);
                sb.append("\n");
            }
            if (!task.isRunning()) {
                // 外部修改状态跳过计算
                return null;
            }
            LuaValue[] values;
            try {
                FormulaService.loadLuaFn(L, task.formula);
                values = L.get().call();
            } catch (LuaException e) {
                task.sb.append("lua脚本运行出错：\n").append(e.getMessage()).append("\n");
                log.warn("lua脚本运行出错", e);
                return null;
            }
            if (!task.isRunning()) {
                // 外部修改状态跳过计算
                return null;
            }
            if (values.length < 1) {
                sb.append("无返回值\n");
                return null;
            }
            var luaValue = values[0];
            if (luaValue.type() == Lua.LuaType.NUMBER) {
                var value = luaValue.toNumber();
                if (!Double.isFinite(value)) {
                    sb.append("返回值是 NaN 或 Infinity\n");
                    return null;
                }
                // 可能会有部分测点未定义，但是有其他公式依赖
                task.cache.putValue(outKey, value);
                sb.append("return ").append(outKey).append(" = ").append(value).append("\n");
                return value;
            } else {
                sb.append("返回值不是数字，跳过结果设置\n");
                return null;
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

    private Lua createLua(LocalDateTime time, LuaContext task) {
        var L = new LuaJit();
        L.openLibrary("table");
        L.openLibrary("math");
        L.openLibrary("debug");

        LuaUtil.set(L, "print", (JFunction) l -> {
            task.sb.append(l.get()).append("\n");
            return 0;
        });
        LuaUtil.set(L, "isRunning", (JFunction) l -> {
            l.push(task.isRunning());
            return 1;
        });
        var timeType = task.formulaArg.getTimeType();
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
            var value = task.cache.getValue(measKey);
            if (value == null) {
                // 默认情况下应该所有程序都会有
                var measValue = getByTime(measKey, timeType, time);
                value = measValue.getValue();
                task.cache.putValue(measKey, value);
            }
            l.push(value);
            return 1;
        });
        LuaUtil.set(L, "getData_osp", (JFunction) l -> {
            var measKey = l.get().toString();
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
        installNilMetaMethod(L);

        return L;
    }

    /// 在 Java 层拦截 number + nil / nil + number，返回那个 number
    private static void installNilMetaMethod(Lua L) {
        L.checkStack(4);
        L.push(0.0);                   // [0]
        if (L.getMetatable(-1) == 0) { // [0] 或 [0, mt]；无元表时返回 0 且不压栈
            L.newTable();              // [0, mt]
        }
        // JFunction 参数栈从 1 开始：1 = 左操作数，2 = 右操作数
        setMeta(L, "__add", l -> {
            if (l.isNumber(1) && l.isNil(2)) {
                l.push(l.toNumber(1));
                return 1;
            }
            if (l.isNil(1) && l.isNumber(2)) {
                l.push(l.toNumber(2));
                return 1;
            }
            return arithError(l);
        });
        setMeta(L, "__sub", l -> {
            if (l.isNumber(1) && l.isNil(2)) {
                l.push(l.toNumber(1));
                return 1;
            }
            if (l.isNil(1) && l.isNumber(2)) {
                l.push(-l.toNumber(2));
                return 1;
            }
            return arithError(l);
        });
        var fn = (JFunction) l -> {
            if (l.isNumber(1) && l.isNil(2)) {
                l.pushNil();
                return 1;
            }
            if (l.isNil(1) && l.isNumber(2)) {
                l.pushNil();
                return 1;
            }
            return arithError(l);
        };
        setMeta(L, "__mul", fn);
        setMeta(L, "__div", fn);
        L.setMetatable(-2);            // [0]，number 类型共享元表
        L.pop(1);                      // []
    }

    private static void setMeta(Lua L, String name, JFunction fn) {
        L.push(fn);
        L.setField(-2, name);
    }

    private static int arithError(Lua l) {
        l.push("attempt to perform arithmetic on a " + l.type(1)
                + " value and a " + l.type(2) + " value");
        return -1;
    }
}
