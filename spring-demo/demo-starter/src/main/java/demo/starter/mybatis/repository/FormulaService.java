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
import org.springframework.beans.factory.InitializingBean;
import org.springframework.stereotype.Service;
import party.iroiro.luajava.JFunction;
import party.iroiro.luajava.Lua;
import party.iroiro.luajava.luajit.LuaJit;

import java.time.LocalDateTime;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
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
    private final Map<LocalDateTime, Map<String, TimedMeasValue>> cache = new ConcurrentHashMap<>();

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

    private void startCache(LocalDateTime time) {
        cache.put(time, new ConcurrentHashMap<>());
    }

    private void stopCache(LocalDateTime time) {
        cache.remove(time);
    }

    public FormulaGraph buildGraph(TimeType timeType) {
        var formulas = toMap(formulaMapper.selectList(null), DefineFormula::getId);
        var formulaArgs = formulaArgMapper.listByKey(null, timeType, null);

        var nodes = new ArrayList<FormulaGraph.Node>();
        var producers = new HashMap<String, List<String>>();
        for (var arg : formulaArgs) {
            var formula = formulas.get(arg.getFormulaId());
            if (formula == null) {
                continue;
            }
            int argCount = formula.getArgCount() == null ? 0 : formula.getArgCount();
            var inKeyList = new ArrayList<String>(argCount);
            for (var inKey : arg.getInKeys(argCount)) {
                inKeyList.add(inKey == null || inKey.isBlank() ? null : inKey);
            }
            var nodeId = "formula-" + arg.getId();
            nodes.add(new FormulaGraph.Node(
                    nodeId,
                    formula.getId(),
                    arg.getId(),
                    formula.getDescription(),
                    argCount,
                    arg.getOutKey(),
                    inKeyList
            ));
            var outKey = arg.getOutKey();
            if (outKey != null && !outKey.isBlank()) {
                producers.computeIfAbsent(outKey, k -> new ArrayList<>()).add(nodeId);
            }
        }

        // 公式输出 Key 与其它公式输入 Key 相同则建立依赖连线
        var edges = new ArrayList<FormulaGraph.Edge>();
        for (var arg : formulaArgs) {
            var formula = formulas.get(arg.getFormulaId());
            if (formula == null) {
                continue;
            }
            int argCount = formula.getArgCount() == null ? 0 : formula.getArgCount();
            var inKeys = arg.getInKeys(argCount);
            var targetId = "formula-" + arg.getId();
            for (int i = 0; i < inKeys.length; i++) {
                var inKey = inKeys[i];
                if (inKey == null || inKey.isBlank()) {
                    continue;
                }
                for (var fromId : producers.getOrDefault(inKey, List.of())) {
                    if (fromId.equals(targetId)) {
                        continue;
                    }
                    edges.add(new FormulaGraph.Edge(fromId, targetId, inKey, i));
                }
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

    public TimedMeasValue getByTime(DefineMeas meas, LocalDateTime time) {
        var column = new StringBuilder();
        var qw = new QueryWrapper<TimedMeasValue>();
        var timeName = meas.getHistoryTimeName();
        column.append(timeName).append(" as time");
        qw.eq(timeName, time);
        buildColumnWhere(meas, column, qw);
        var measValues = measMapper.listTimedMeasValueSql(meas.getHistoryTableName(), column.toString(), qw);
        var value = measValues == null || measValues.isEmpty() ? new TimedMeasValue() : measValues.get(0);
        var map = cache.get(time);
        if (map != null) {
            map.put(meas.getMeasKey(), value);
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

    public void setByTime(DefineMeas define, LocalDateTime time, double value, int quality) {
        measMapper.insertTimedMeasValueSql(define, time);
        measMapper.updateTimedMeasValueSql(define, time, value, quality);
        var map = cache.get(time);
        if (map != null) {
            var measValue = new TimedMeasValue();
            measValue.setId(define.getMeasKey());
            measValue.setTime(time);
            measValue.setValue(value);
            measValue.setQuality(quality);
            map.put(define.getMeasKey(), measValue);
        }
    }

    public String runLuaAll(LocalDateTime time, TimeType timeType) {
        startCache(time);
        var formulaMap = toMap(formulaMapper.selectList(null), DefineFormula::getId);
        var formulaArgs = formulaArgMapper.listByKey(null, timeType, null);
        var nodes = new ConcurrentHashMap<String, List<RunTask>>();
        for (var formulaArg : formulaArgs) {
            var formula = formulaMap.get(formulaArg.getFormulaId());
            if (formula == null) {
                continue;
            }
            var outKey = formulaArg.getOutKey();
            var inKeys = formulaArg.getInKeys(formula.getArgCount());
            // 所有参数必须不为空，否则不进入计算
            var valid = true;
            for (var inKey : inKeys) {
                if (inKey == null) {
                    valid = false;
                    break;
                }
            }
            if (!valid || findDefine(outKey, timeType) == null) {
                continue;
            }
            nodes.computeIfAbsent(outKey, k -> new ArrayList<>())
                    .add(new RunTask(formula, formulaArg, inKeys));
        }
        if (nodes.isEmpty()) {
            return "";
        }

        var pending = new ConcurrentHashMap<String, Integer>();
        var dependents = new HashMap<String, Set<String>>();
        var ready = new ArrayDeque<String>();
        for (var entry : nodes.entrySet()) {
            var outKey = entry.getKey();
            var deps = new HashSet<String>();
            for (var task : entry.getValue()) {
                for (var inKey : task.inKeys()) {
                    if (outKey.equals(inKey)) {
                        continue;
                    }
                    var inDefine = findDefine(inKey, timeType);
                    // otherMeas 视为已有数据，无需等待
                    if (inDefine != null && Boolean.TRUE.equals(inDefine.getOtherMeas())) {
                        continue;
                    }
                    if (nodes.containsKey(inKey)) {
                        deps.add(inKey);
                    }
                }
            }
            pending.put(outKey, deps.size());
            if (deps.isEmpty()) {
                ready.add(outKey);
            }
            for (var dep : deps) {
                dependents.computeIfAbsent(dep, k -> new HashSet<>()).add(outKey);
            }
        }

        // 计算可调度节点数量，避免存在循环依赖时无限等待
        var simPending = new HashMap<>(pending);
        var simQueue = new ArrayDeque<>(ready);
        int schedulable = 0;
        while (!simQueue.isEmpty()) {
            var key = simQueue.poll();
            schedulable++;
            for (var dependent : dependents.getOrDefault(key, Set.of())) {
                if (simPending.merge(dependent, -1, Integer::sum) == 0) {
                    simQueue.add(dependent);
                }
            }
        }
        if (schedulable < nodes.size()) {
            log.warn("公式存在循环依赖或依赖不可达，已跳过部分公式: timeType={}, total={}, schedulable={}",
                    timeType, nodes.size(), schedulable);
        }
        if (schedulable == 0) {
            return "";
        }

        var sf = new StringBuffer();
        var latch = new CountDownLatch(schedulable);
        for (var outKey : ready) {
            submitRun(outKey, nodes, dependents, pending, latch, time, sf);
        }
        try {
            latch.await();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        stopCache(time);
        return sf.toString();
    }

    private void submitRun(
            String outKey, Map<String, List<RunTask>> nodes, Map<String, Set<String>> dependents,
            Map<String, Integer> pending, CountDownLatch latch, LocalDateTime time, StringBuffer sf
    ) {
        Threads.execute(() -> {
            try {
                var sb = new StringBuilder();
                for (var task : nodes.get(outKey)) {
                    sb.setLength(0);
                    var formula = task.formula();
                    runLua(formula, task.formulaArg(), time, sb);
                    sf.append("\nformulaId=").append(formula.getId()).append("\n").append(sb);
                }
            } catch (Exception e) {
                log.warn("公式计算异常: outKey={}", outKey, e);
            } finally {
                nodes.remove(outKey);
                for (var dependent : dependents.getOrDefault(outKey, Set.of())) {
                    if (pending.merge(dependent, -1, Integer::sum) == 0) {
                        submitRun(dependent, nodes, dependents, pending, latch, time, sf);
                    }
                }
                latch.countDown();
            }
        });
    }

    private record RunTask(DefineFormula formula, DefineFormulaArg formulaArg, String[] inKeys) {
    }

    public void runLua(
            DefineFormula formula, DefineFormulaArg formulaArg,
            LocalDateTime time, StringBuilder sb
    ) {
        var timeType = formulaArg.getTimeType();
        var outKey = formulaArg.getOutKey();
        var out = findDefine(outKey, timeType);
        if (out == null) {
            return;
        }
        var inKeys = formulaArg.getInKeys(formula.getArgCount());
        try (var L = createLua(time, timeType, sb)) {
            for (int i = 0, argsLength = inKeys.length; i < argsLength; i++) {
                var measKey = inKeys[i];
                if (measKey == null) {
                    // 所有参数必须不为空，否则不进入计算
                    sb.append("arg").append(i).append(" 未绑定id，跳过计算");
                    return;
                }
                var argN = "arg" + i;
                LuaUtil.set(L, "meas" + i, measKey);
                var meas = findDefine(measKey, timeType);
                if (Boolean.TRUE.equals(meas.getOtherMeas())) {
                    // 其他系统的数据一般需要其他取数方式，需要专门定义lua方法来单独获取
                    sb.append(argN).append(": ").append(measKey).append(" = <otherSystem>").append("\n");
                    continue;
                }
                var measValue = getByTime(meas, time);
                // Lua 中依次对应 arg0 ~ argN
                var value1 = measValue.getValue();
                LuaUtil.set(L, argN, value1);
                sb.append(argN).append(": ").append(measKey).append(" = ").append(value1).append("\n");
            }
            var values = L.eval(formula.getLuaScript());
            if (values.length < 1) {
                sb.append("无返回值");
                return;
            }
            var luaValue = values[0];
            if (luaValue.type() == Lua.LuaType.NUMBER) {
                var value = luaValue.toNumber();
                setByTime(out, time, value, 1);
                sb.append("return ").append(outKey).append(" = ").append(value).append("\n");
            } else {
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

    private Lua createLua(LocalDateTime time, TimeType timeType, StringBuilder sb) {
        var L = new LuaJit();
        L.openLibrary("table");
        L.openLibrary("math");

        LuaUtil.set(L, "print", (JFunction) l -> {
            synchronized (sb) {
                sb.append(l.get()).append("\n");
            }
            return 0;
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


        // var map = new HashMap<String, Object>();
        // map = new HashMap<>();
        // LuaUtil.set(L, "double", map);
        LuaUtil.set(L, "getData", (JFunction) l -> {
            var measKey = l.get().toString();
            var define = findDefine(measKey, timeType);
            if (define == null) {
                l.push(0.0);
            } else {
                var value = getByTime(define, time);
                l.push(value.getValue());
            }
            return 1;
        });

        return L;
    }

}
