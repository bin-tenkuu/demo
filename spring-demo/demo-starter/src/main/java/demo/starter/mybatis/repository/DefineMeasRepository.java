package demo.starter.mybatis.repository;

import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import demo.core.enums.TimeType;
import demo.starter.mybatis.entity.DefineMeas;
import demo.starter.mybatis.entity.TimedMeasValue;
import demo.starter.mybatis.mapper.DefineMeasMapper;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;

import java.time.LocalDateTime;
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
public class DefineMeasRepository {
    private final DefineMeasMapper baseMapper;

    public DefineMeas findDefine(String measKey, TimeType timeType) {
        return baseMapper.selectByIdAndType(measKey, timeType);
    }

    public TimedMeasValue getByTime(String measKey, TimeType timeType, LocalDateTime time) {
        var define = findDefine(measKey, timeType);
        if (define == null) {
            return null;
        }
        var column = new StringBuilder();
        var qw = new QueryWrapper<TimedMeasValue>();
        var timeName = define.getHistoryTimeName();
        column.append(timeName).append(" as time");
        qw.eq(timeName, time);
        buildColumnWhere(measKey, define, column, qw);
        var measValues = baseMapper.listTimedMeasValueSql(define.getHistoryTableName(), column.toString(), qw);
        if (measValues == null || measValues.isEmpty()) {
            return null;
        }
        return measValues.get(0);
    }

    public Map<LocalDateTime, TimedMeasValue> getByTime(
            String measKey, TimeType timeType, LocalDateTime start, LocalDateTime end
    ) {
        var define = findDefine(measKey, timeType);
        if (define == null) {
            return Map.of();
        }
        var column = new StringBuilder();
        var qw = new QueryWrapper<TimedMeasValue>();
        var timeName = define.getHistoryTimeName();
        column.append(timeName).append(" as time");
        qw.ge(timeName, start).lt(timeName, end);
        buildColumnWhere(measKey, define, column, qw);
        var measValues = baseMapper.listTimedMeasValueSql(define.getHistoryTableName(), column.toString(), qw);
        if (measValues == null || measValues.isEmpty()) {
            return Map.of();
        }
        return toMap(measValues, TimedMeasValue::getTime);
    }

    private static <K, V> Map<K, V> toMap(List<V> list, Function<V, K> mapper) {
        var map = new HashMap<K, V>();
        for (var v : list) {
            map.put(mapper.apply(v), v);
        }
        return map;
    }

    private static void buildColumnWhere(
            String measKey, DefineMeas define, StringBuilder column, QueryWrapper<TimedMeasValue> qw
    ) {
        var idName = define.getHistoryIdName();
        if (idName != null) {
            column.append(",").append(idName).append(" as id");
            qw.eq(idName, measKey);
        }
        column.append(",").append(define.getHistoryValueName()).append(" as value");
        var qualityName = define.getHistoryQualityName();
        if (qualityName != null) {
            column.append(", ").append(qualityName).append(" as quality");
        }
    }
}
