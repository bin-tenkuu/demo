package demo.starter.mybatis.controller;

import demo.core.model.ResultModel;
import demo.starter.mybatis.entity.DefineMeas;
import demo.starter.mybatis.mapper.DefineMeasMapper;
import demo.starter.mybatis.query.DefineMeasQuery;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import lombok.RequiredArgsConstructor;
import org.springframework.web.bind.annotation.*;

import java.util.List;

/**
 * @author bin
 * @since 2026/12/16
 */
@Tag(name = "DefineMeas")
@RequestMapping("/api/DefineMeas")
@RestController
@RequiredArgsConstructor
public class DefineMeasController {
    private final DefineMeasMapper mapper;

    @Operation(summary = "查询")
    @PostMapping("/page")
    public ResultModel<List<DefineMeas>> page(@RequestBody DefineMeasQuery query) {
        var page = mapper.selectPage(query.toPage(), query.toQuery());
        return ResultModel.success(page);
    }

    @Operation(summary = "新增")
    @PostMapping("/insert")
    public ResultModel<?> insert(@RequestBody @Valid DefineMeas measDefine) {
        mapper.insert(measDefine);
        return ResultModel.success();
    }

    @Operation(summary = "修改本时间类型")
    @PostMapping("/updateByIdAndType")
    public ResultModel<?> updateByIdAndType(@RequestBody @Valid DefineMeas measDefine) {
        mapper.updateByIdAndType(measDefine);
        return ResultModel.success();
    }

    @Operation(summary = "修改全部时间类型")
    @PostMapping("/updateById")
    public ResultModel<?> updateById(@RequestBody @Valid DefineMeas measDefine) {
        mapper.updateById(measDefine);
        return ResultModel.success();
    }

    @Operation(summary = "删除本时间类型")
    @PostMapping("/deleteByIdAndType")
    public ResultModel<?> deleteByIdAndType(@RequestBody DefineMeas measDefine) {
        mapper.deleteByIdAndType(measDefine.getMeasKey(), measDefine.getTimeType());
        return ResultModel.success();
    }

    @Operation(summary = "删除全部时间类型")
    @PostMapping("/deleteById")
    public ResultModel<?> deleteById(@RequestBody DefineMeas measDefine) {
        mapper.deleteById(measDefine.getMeasKey());
        return ResultModel.success();
    }

    @Operation(summary = "已定义测点，filter=true时去除已在公式定义绑定输出的测点")
    @GetMapping("/measKyes")
    public ResultModel<List<String>> measKeys(@RequestParam Boolean filter) {
        var list = mapper.listMeasKey(filter);
        return ResultModel.success(list);
    }

}
