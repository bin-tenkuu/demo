package demo.starter.mybatis.model;

import com.fasterxml.jackson.annotation.JsonFormat;
import demo.core.constant.DateConstant;
import demo.core.enums.TimeType;
import demo.starter.mybatis.entity.DefineFormulaArg;
import lombok.Getter;
import lombok.Setter;

import java.time.LocalDateTime;

/**
 * @author bin
 * @since 2026/12/17
 */
@Getter
@Setter
public class DefineFormulaArgRun {
    private DefineFormulaArg formulaArg;
    private TimeType timeType;
    @JsonFormat(pattern = DateConstant.DATE_TIME_FORMAT)
    private LocalDateTime time;
}
