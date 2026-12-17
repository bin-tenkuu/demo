package demo.starter.mybatis.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import demo.core.enums.TimeType;
import demo.starter.mybatis.entity.DefineFormulaArg;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;

import java.util.List;

/**
 * @author bin
 * @since 2026/12/16
 */
@Mapper
public interface DefineFormulaArgMapper extends BaseMapper<DefineFormulaArg> {

    List<DefineFormulaArg> listByKey(
            @Param("formulaId") Long formulaId,
            @Param("timeType") TimeType timeType,
            @Param("outKey") String outKey
    );

    void deleteByFormulaId(@Param("formulaId") Long id);
}
