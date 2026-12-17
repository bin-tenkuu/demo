package demo.starter.mybatis.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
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

    List<DefineFormulaArg> listByFormulaId(@Param("formulaId") Long id);

    void deleteByFormulaId(@Param("formulaId") Long id);
}
