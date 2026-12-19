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
import party.iroiro.luajava.LuaException;
import party.iroiro.luajava.luajit.LuaJit;
import party.iroiro.luajava.value.LuaValue;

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
            for (var i = 0; i < argCount; i++) {
                var inKey = arg.getInKey(i);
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
            var targetId = "formula-" + arg.getId();
            int argCount = formula.getArgCount() == null ? 0 : formula.getArgCount();
            for (var i = 0; i < argCount; i++) {
                var inKey = arg.getInKey(i);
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
            // 所有参数必须不为空，否则不进入计算
            var valid = true;
            var argCount = formula.getArgCount();
            var inKeys = new String[argCount];
            for (var i = 0; i < argCount; i++) {
                var inKey = formulaArg.getInKey(i);
                if (inKey == null) {
                    valid = false;
                    break;
                }
                inKeys[i] = inKey;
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
        var argCount = formula.getArgCount();
        try (var L = createLua(time, timeType, sb)) {
            LuaUtil.set(L, "measOut", outKey);
            for (var i = 0; i < argCount; i++) {
                var inKey = formulaArg.getInKey(i);
                var type = formula.getType(i);
                var argN = "arg" + i;
                switch (type) {
                    case 0 -> {
                        LuaUtil.set(L, "arg" + i, inKey);
                        sb.append(argN).append(" = '").append(inKey).append("'");
                        if (inKey == null) {
                            // 所有参数必须不为空，否则不进入计算
                            sb.append(argN).append(" 绑定为空，跳过计算\n");
                            return;
                        }
                        var meas = findDefine(inKey, timeType);
                        if (meas == null) {
                            // 有测点不存在，跳过
                            sb.append(argN).append(" 未找到对应测点id，跳过计算");
                            continue;
                        }
                        var measValue = getByTime(meas, time);
                        // Lua 中依次对应 arg0 ~ argN
                        var value = measValue.getValue();
                        var name = "value" + i;
                        LuaUtil.set(L, name, value);
                        sb.append("; ").append(name).append(" = ").append(value);
                    }
                    case 1 -> {
                        LuaUtil.set(L, "arg" + i, inKey);
                        sb.append(argN).append(" = '").append(inKey).append("'");
                    }
                    case 2 -> {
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
                sb.append("lua脚本运行出错：").append(e.getMessage());
                log.warn("lua脚本运行出错", e);
                return;
            }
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
            var define = findDefine(measKey, timeType);
            if (define == null) {
                l.push(0.0);
            } else {
                var value = getByTime(define, time);
                l.push(value.getValue());
            }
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

        return L;
    }

}
