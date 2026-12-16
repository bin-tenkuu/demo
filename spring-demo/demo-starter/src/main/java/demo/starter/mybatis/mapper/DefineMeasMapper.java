package demo.starter.mybatis.mapper;

import com.baomidou.mybatisplus.core.conditions.Wrapper;
import com.baomidou.mybatisplus.core.mapper.Mapper;
import com.baomidou.mybatisplus.core.metadata.IPage;
import com.baomidou.mybatisplus.core.toolkit.Constants;
import demo.core.enums.TimeType;
import demo.starter.mybatis.entity.DefineMeas;
import demo.starter.mybatis.entity.TimedMeasValue;
import org.apache.ibatis.annotations.Param;

import java.time.LocalDateTime;
import java.util.List;

/**
 * @author bin
 * @since 2026/12/16
 */
public interface DefineMeasMapper extends Mapper<DefineMeas> {
    List<String> listMeasKey(@Param("filter") Boolean filter);

    void insert(DefineMeas define);

    void deleteById(@Param("measKey") String measKey);

    void deleteByIdAndType(@Param("measKey") String measKey, @Param("timeType") TimeType timeType);

    void updateById(DefineMeas define);

    void updateByIdAndType(DefineMeas define);

    <P extends IPage<DefineMeas>>
    P selectPage(P page, @Param(Constants.WRAPPER) Wrapper<DefineMeas> queryWrapper);

    DefineMeas selectByIdAndType(
            @Param("measKey") String measKey,
            @Param("timeType") TimeType timeType
    );

    DefineMeas selectByTableAndType(
            @Param("tableNo") Integer tableNo,
            @Param("columnNo") Integer columnNo,
            @Param("timeType") TimeType timeType
    );

    List<TimedMeasValue> listTimedMeasValueSql(
            @Param("table") String table, @Param("column") String column,
            @Param(Constants.WRAPPER) Wrapper<TimedMeasValue> queryWrapper
    );

    /// 保证采样表有对应行
    void insertTimedMeasValueSql(
            @Param("define") DefineMeas defineMeas,
            @Param("time") LocalDateTime time,
            @Param("id") String id
    );

    /// 更新数据到对应行
    void updateTimedMeasValueSql(
            @Param("define") DefineMeas defineMeas,
            @Param("time") LocalDateTime time,
            @Param("id") String id,
            @Param("value") Double value,
            @Param("quality") Integer quality
    );
}
