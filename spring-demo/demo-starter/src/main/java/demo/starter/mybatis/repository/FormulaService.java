package demo.starter.mybatis.repository;

import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import demo.core.enums.TimeType;
import demo.starter.mybatis.entity.DefineFormula;
import demo.starter.mybatis.entity.DefineFormulaArg;
import demo.starter.mybatis.entity.DefineMeas;
import demo.starter.mybatis.entity.TimedMeasValue;
import demo.starter.mybatis.mapper.DefineFormulaArgMapper;
import demo.starter.mybatis.mapper.DefineFormulaMapper;
import demo.starter.mybatis.mapper.DefineMeasMapper;
import demo.starter.util.LuaUtil;
import jakarta.validation.constraints.NotNull;
import lombok.RequiredArgsConstructor;
import org.springframework.beans.factory.InitializingBean;
import org.springframework.stereotype.Service;
import party.iroiro.luajava.Consts;
import party.iroiro.luajava.JFunction;
import party.iroiro.luajava.Lua;
import party.iroiro.luajava.luajit.LuaJit;
import party.iroiro.luajava.value.LuaValue;

import java.time.LocalDateTime;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * @author bin
 * @since 2026/12/16
 */
@Service
@RequiredArgsConstructor
public class FormulaService implements InitializingBean {
    private final EnumMap<TimeType, Map<String, DefineMeas>> measMap = new EnumMap<>(TimeType.class);
    private final Map<LocalDateTime, Map<String, TimedMeasValue>> cache = new HashMap<>();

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
        measMap.computeIfAbsent(meas.getTimeType(), k -> new HashMap<>())
                .put(meas.getMeasKey(), meas);
    }

    public void startCache(LocalDateTime time) {
        cache.put(time, new HashMap<>());
    }

    public void stopCache(LocalDateTime time) {
        cache.remove(time);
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

    public TimedMeasValue getByTime(DefineMeas define, LocalDateTime time) {
        var column = new StringBuilder();
        var qw = new QueryWrapper<TimedMeasValue>();
        var timeName = define.getHistoryTimeName();
        column.append(timeName).append(" as time");
        qw.eq(timeName, time);
        buildColumnWhere(define, column, qw);
        var measValues = measMapper.listTimedMeasValueSql(define.getHistoryTableName(), column.toString(), qw);
        var value = measValues == null || measValues.isEmpty() ? new TimedMeasValue() : measValues.get(0);
        var map = cache.get(time);
        if (map != null) {
            map.put(define.getMeasKey(), value);
        }
        return value;
    }

    public Map<LocalDateTime, TimedMeasValue> getByTime(DefineMeas define, LocalDateTime start, LocalDateTime end) {
        var column = new StringBuilder();
        var qw = new QueryWrapper<TimedMeasValue>();
        var timeName = define.getHistoryTimeName();
        column.append(timeName).append(" as time");
        qw.ge(timeName, start).lt(timeName, end);
        buildColumnWhere(define, column, qw);
        var measValues = measMapper.listTimedMeasValueSql(define.getHistoryTableName(), column.toString(), qw);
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

    public void runLua(Long formulaId, LocalDateTime time, TimeType timeType, StringBuilder sb) {
        var formula = formulaMapper.selectById(formulaId);
        var formulaArgs = formulaArgMapper.listByFormulaId(formulaId);
        for (var formulaArg : formulaArgs) {
            runLua(formula, formulaArg, time, timeType, sb);
        }
    }

    public void runLuaAll(LocalDateTime time, TimeType timeType, StringBuilder sb) {
        var formulaMap = toMap(formulaMapper.selectList(null), DefineFormula::getId);
        var formulaArgs = formulaArgMapper.selectList(null);
        for (var formulaArg : formulaArgs) {
            var formula = formulaMap.get(formulaArg.getFormulaId());
            if (formula == null) {
                continue;
            }
            runLua(formula, formulaArg, time, timeType, sb);
        }
    }

    public void runLua(
            DefineFormula formula, DefineFormulaArg formulaArg,
            LocalDateTime time, TimeType timeType, StringBuilder sb
    ) {
        var out = findDefine(formulaArg.getOutKey(), timeType);
        if (out == null) {
            return;
        }
        var inKeys = formulaArg.getInKeys(formula.getArgCount());
        // 所有参数必须不为空，否则不进入计算
        for (var inKey : inKeys) {
            if (inKey == null) {
                return;
            }
        }
        try (var L = createLua(time, timeType, sb)) {
            var values = eval(L, formula.getLuaScript(), inKeys);
            if (values.length < 1) {
                return;
            }
            var value = values[0];
            if (value.type() == Lua.LuaType.NUMBER) {
                setByTime(out, time, value.toNumber(), 1);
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

        if (sb != null) {
            LuaUtil.set(L, "print", (JFunction) l -> {
                sb.append(l.get()).append("\n");
                return 0;
            });
        } else {
            LuaUtil.set(L, "print", (JFunction) l -> {
                l.get();
                return 0;
            });
        }
        LuaUtil.set(L, "timeType", timeType.name());
        var map = new HashMap<String, JFunction>();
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

        return L;
    }

    @NotNull
    private LuaValue[] eval(Lua L, String luaScript, String[] args) {
        if (args.length == 0) {
            return new LuaValue[0];
        }
        // 将 args 全部压栈传参，Lua 中依次对应 arg0 ~ argN
        var names = new StringBuilder();
        for (var i = 0; i < args.length; i++) {
            if (i > 0) {
                names.append(", ");
            }
            names.append("arg").append(i);
        }
        L.load("local " + names + " = ...;\n" + luaScript);
        for (var arg : args) {
            L.push(arg);
        }
        L.pCall(args.length, Consts.LUA_MULTRET);
        int top = L.getTop();
        var results = new LuaValue[top];
        for (int i = top; i > 0; i--) {
            results[i - 1] = L.get();
        }
        return results;
    }

}
