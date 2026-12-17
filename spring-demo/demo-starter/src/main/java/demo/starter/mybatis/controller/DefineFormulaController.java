package demo.starter.mybatis.controller;

import demo.core.model.ResultModel;
import demo.starter.mybatis.entity.DefineFormula;
import demo.starter.mybatis.entity.DefineFormulaArg;
import demo.starter.mybatis.mapper.DefineFormulaArgMapper;
import demo.starter.mybatis.mapper.DefineFormulaMapper;
import demo.starter.mybatis.model.DefineFormulaArgRun;
import demo.starter.mybatis.model.FormulaGraph;
import demo.starter.mybatis.query.DefineFormulaQuery;
import demo.starter.mybatis.repository.FormulaService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import lombok.RequiredArgsConstructor;
import org.springframework.core.io.ClassPathResource;
import org.springframework.core.io.Resource;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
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
    private final FormulaService formulaService;

    @Operation(summary = "公式-查询")
    @PostMapping("/page")
    public ResultModel<List<DefineFormula>> page(@RequestBody DefineFormulaQuery query) {
        var page = mapper.selectPage(query.toPage(), query.toQuery());
        return ResultModel.success(page);
    }

    @Operation(summary = "公式-新增")
    @PostMapping("/insert")
    public ResultModel<?> insert(@RequestBody @Valid DefineFormula formula) {
        mapper.insert(formula);
        return ResultModel.success();
    }

    @Operation(summary = "公式-修改")
    @PostMapping("/updateByIdAndType")
    public ResultModel<?> updateByIdAndType(@RequestBody @Valid DefineFormula formula) {
        mapper.updateById(formula);
        return ResultModel.success();
    }

    @Operation(summary = "公式-删除")
    @PostMapping("/deleteById")
    public ResultModel<?> deleteById(@RequestBody DefineFormula formula) {
        mapper.deleteById(formula.getId());
        argMapper.deleteById(formula.getId());
        return ResultModel.success();
    }

    @Operation(summary = "公式-调试运行")
    @PostMapping("/debug-run")
    public ResultModel<String> debugRun(@RequestBody DefineFormulaArgRun argRun) {
        var sb = new StringBuilder();
        var formulaArg = argRun.getFormulaArg();
        var timeType = argRun.getTimeType();
        var formula = mapper.selectById(formulaArg.getFormulaId());
        var curr = timeType.truncatedTo(argRun.getTime());
        formulaService.runLua(formula, formulaArg, curr, timeType, sb);
        return ResultModel.success(sb.toString());
    }

    @Operation(summary = "公式-运行全部一次")
    @PostMapping("/run")
    public ResultModel<String> run(@RequestBody DefineFormulaArgRun argRun) {
        var timeType = argRun.getTimeType();
        var curr = timeType.truncatedTo(argRun.getTime());
        var log = formulaService.runLuaAll(curr, timeType);
        return ResultModel.success(log);
    }

    @Operation(summary = "lua脚本定义")
    @GetMapping("/lua")
    public ResponseEntity<Resource> getText2() {
        ClassPathResource resource = new ClassPathResource("/lua.lua");
        return ResponseEntity.ok()
                .contentType(MediaType.TEXT_PLAIN)
                .body(resource);
    }

    @Operation(summary = "公式-参数绑定关系图")
    @GetMapping("/graph")
    public ResultModel<FormulaGraph> graph() {
        return ResultModel.success(formulaService.buildGraph());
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

    @Operation(summary = "参数-删除")
    @PostMapping("/arg/deleteById")
    public ResultModel<?> argDeleteById(@RequestBody DefineFormulaArg arg) {
        argMapper.deleteById(arg.getId());
        return ResultModel.success();
    }

}
