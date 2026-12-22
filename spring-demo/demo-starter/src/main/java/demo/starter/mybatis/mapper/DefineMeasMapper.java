package demo.starter.mybatis.mapper;

import com.baomidou.mybatisplus.core.conditions.Wrapper;
import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.baomidou.mybatisplus.core.toolkit.Constants;
import demo.core.enums.TimeType;
import demo.starter.mybatis.entity.DefineMeas;
import demo.starter.mybatis.entity.TimedMeasValue;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.session.ResultHandler;

import java.time.LocalDateTime;
import java.util.List;

/**
 * @author bin
 * @since 2026/12/16
 */
public interface DefineMeasMapper extends BaseMapper<DefineMeas> {
    List<DefineMeas> listMeasKeyName(@Param("timeType") TimeType timeType);

    List<String> listUsedMeasKey(@Param("timeType") TimeType timeType);

    List<DefineMeas> listByMeasKey(@Param("measKey") String measKey);

    DefineMeas selectByIdAndType(@Param("measKey") String measKey, @Param("timeType") TimeType timeType);

    List<TimedMeasValue> listTimedMeasValueSql(
            @Param("table") String table, @Param("column") String column,
            @Param(Constants.WRAPPER) Wrapper<TimedMeasValue> queryWrapper
    );

    /// 保证采样表有对应行
    void insertTimedMeasValueSql(
            @Param("define") DefineMeas defineMeas,
            @Param("time") LocalDateTime time
    );

    /// 更新数据到对应行
    void updateTimedMeasValueSql(
            @Param("define") DefineMeas defineMeas,
            @Param("time") LocalDateTime time,
            @Param("value") double value,
            @Param("quality") int quality
    );

    void selectAll(ResultHandler<DefineMeas> handler);
}
