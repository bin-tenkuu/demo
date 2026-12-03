package demo.starter.controller;

import demo.core.enums.TimeType;
import demo.core.model.ResultModel;
import demo.core.util.TimeTypeTasker;
import demo.starter.task.FormulaTask;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.Parameter;
import io.swagger.v3.oas.annotations.media.Schema;
import io.swagger.v3.oas.annotations.tags.Tag;
import lombok.RequiredArgsConstructor;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.time.LocalDateTime;
import java.util.List;

/**
 * @author bin
 * @since 2026/12/03
 */
@Tag(name = "FormulaTask")
@RestController
@RequestMapping("/FormulaTask")
@RequiredArgsConstructor
public class FormulaTaskController {
    @Operation(summary = "FormulaTask-开始计算")
    @GetMapping("/start")
    public ResultModel<?> rhptApiDataStart(
            @RequestParam LocalDateTime start, @RequestParam LocalDateTime end,
            @Parameter(description = "时间类型", schema = @Schema(
                    type = "array",
                    implementation = TimeType[].class,
                    allowableValues = {"year", "month", "day", "hour", "min15"}
            ))
            @RequestParam TimeType[] timeTypes
    ) {
        var set = TimeTypeTasker.noneSet();
        set.addAll(List.of(timeTypes));
        var time = TimeType.min15.truncatedTo(start);
        while (time.isBefore(end)) {
            FormulaTask.addDateTime(time, set);
            time = TimeType.min15.addTo(time);
        }
        FormulaTask.start();
        return ResultModel.success(FormulaTask.getCalcTime());
    }

    @Operation(summary = "FormulaTask-当前计算")
    @GetMapping("/list")
    public ResultModel<?> rhptApiDataList() {
        return ResultModel.success(FormulaTask.getCalcTime());
    }

    @Operation(summary = "FormulaTask-清空计算")
    @GetMapping("/clear")
    public ResultModel<?> clear() {
        FormulaTask.clear();
        return ResultModel.success(FormulaTask.getCalcTime());
    }
}
