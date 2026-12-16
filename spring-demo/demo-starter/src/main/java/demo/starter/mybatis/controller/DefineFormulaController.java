package demo.starter.mybatis.controller;

import demo.core.model.ResultModel;
import demo.starter.mybatis.entity.DefineFormula;
import demo.starter.mybatis.entity.DefineFormulaArg;
import demo.starter.mybatis.mapper.DefineFormulaArgMapper;
import demo.starter.mybatis.mapper.DefineFormulaMapper;
import demo.starter.mybatis.query.DefineFormulaQuery;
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
@Tag(name = "DefineFormula")
@RequestMapping("/api/DefineFormula")
@RestController
@RequiredArgsConstructor
public class DefineFormulaController {
    private final DefineFormulaMapper mapper;
    private final DefineFormulaArgMapper argMapper;

    @Operation(summary = "公式-查询")
    @PostMapping("/page")
    public ResultModel<List<DefineFormula>> page(@RequestBody DefineFormulaQuery query) {
        var page = mapper.selectPage(query.toPage(), query.toQuery());
        return ResultModel.success(page);
    }

    @Operation(summary = "公式-新增")
    @PostMapping("/insert")
    public ResultModel<?> insert(@RequestBody @Valid DefineFormula measDefine) {
        mapper.insert(measDefine);
        return ResultModel.success();
    }

    @Operation(summary = "公式-修改")
    @PostMapping("/updateByIdAndType")
    public ResultModel<?> updateByIdAndType(@RequestBody @Valid DefineFormula measDefine) {
        mapper.updateById(measDefine);
        return ResultModel.success();
    }

    @Operation(summary = "公式-删除")
    @PostMapping("/deleteById")
    public ResultModel<?> deleteById(@RequestBody DefineFormula measDefine) {
        mapper.deleteById(measDefine.getId());
        return ResultModel.success();
    }

    @Operation(summary = "参数-查询")
    @GetMapping("/arg/list")
    public ResultModel<List<DefineFormulaArg>> page(@RequestParam Long formulaId) {
        var page = argMapper.listByFormulaId(formulaId);
        return ResultModel.success(page);
    }

    @Operation(summary = "参数-新增")
    @PostMapping("/arg/insert")
    public ResultModel<?> argInsert(@RequestBody @Valid DefineFormulaArg arg) {
        argMapper.insert(arg);
        return ResultModel.success();
    }

    @Operation(summary = "参数-修改")
    @PostMapping("/arg/updateById")
    public ResultModel<?> argUpdateById(@RequestBody @Valid DefineFormulaArg arg) {
        argMapper.updateById(arg);
        return ResultModel.success();
    }
}
