package demo.starter.mybatis.controller;

import demo.core.enums.TimeType;
import demo.core.exception.ResultException;
import demo.core.model.ResultModel;
import demo.starter.mybatis.entity.DefineFormula;
import demo.starter.mybatis.entity.DefineFormulaArg;
import demo.starter.mybatis.mapper.DefineFormulaArgMapper;
import demo.starter.mybatis.mapper.DefineFormulaMapper;
import demo.starter.mybatis.model.DefineFormulaArgRun;
import demo.starter.mybatis.model.FormulaGraph;
import demo.starter.mybatis.query.DefineFormulaQuery;
import demo.starter.mybatis.service.FormulaService;
import demo.starter.mybatis.service.lua.LuaCache;
import demo.starter.mybatis.service.lua.LuaFormulaParam;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import lombok.RequiredArgsConstructor;
import org.springframework.core.io.ClassPathResource;
import org.springframework.core.io.Resource;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.EnumSet;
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

    @Operation(summary = "公式-详情")
    @GetMapping("/getById")
    public ResultModel<DefineFormula> getById(@RequestParam Long id) {
        return ResultModel.success(mapper.selectById(id));
    }

    @Operation(summary = "公式-新增")
    @PostMapping("/insert")
    public ResultModel<?> insert(@RequestBody @Valid DefineFormula formula) {
        checkFormula(formula);
        mapper.insert(formula);
        formulaService.putFormula(formula);
        return ResultModel.success();
    }

    @Operation(summary = "公式-修改")
    @PostMapping("/updateByIdAndType")
    public ResultModel<?> updateByIdAndType(@RequestBody @Valid DefineFormula formula) {
        checkFormula(formula);
        mapper.updateById(formula);
        formulaService.putFormula(formula);
        return ResultModel.success();
    }

    private void checkFormula(DefineFormula formula) {
        int argCount = formula.getArgCount();
        for (var i = 0; i < argCount; i++) {
            if (formula.getType(i) == DefineFormula.TYPE_NUMBER) {
                var arg = formula.getArg(i);
                try {
                    Double.valueOf(arg);
                } catch (NumberFormatException e) {
                    throw new ResultException("arg" + i + " 不是数字");
                }
            }
        }
    }

    @Operation(summary = "公式-删除")
    @PostMapping("/deleteById")
    public ResultModel<?> deleteById(@RequestBody DefineFormula formula) {
        mapper.deleteById(formula.getId());
        argMapper.deleteByFormulaId(formula.getId());
        formulaService.clearFormula(formula.getId());
        return ResultModel.success();
    }

    @Operation(summary = "公式-调试运行")
    @PostMapping("/debug-run")
    public ResultModel<LuaCache> debugRun(@RequestBody DefineFormulaArgRun argRun) {
        var timeType = argRun.getTimeType();
        var curr = timeType.truncatedTo(argRun.getTime());
        var argId = argRun.getArgId();
        var cache = formulaService.runLuaOne(curr, argId);
        return ResultModel.success(cache);
    }

    @Operation(summary = "公式-运行全部一次")
    @PostMapping("/run")
    public ResultModel<LuaCache> run(@RequestBody LuaFormulaParam param) {
        var timeType = param.getTimeType();
        param.setTime(timeType.truncatedTo(param.getTime()));
        var cache = formulaService.runLuaParam(param);
        return ResultModel.success(cache);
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
    public ResultModel<FormulaGraph> graph(@RequestParam TimeType timeType) {
        return ResultModel.success(formulaService.buildGraph(timeType));
    }

    @Operation(summary = "参数-查询")
    @GetMapping("/arg/list")
    public ResultModel<List<DefineFormulaArg>> page(
            @RequestParam Long formulaId,
            @RequestParam(required = false) TimeType timeType
    ) {
        var page = argMapper.listByKey(formulaId, timeType, null);
        return ResultModel.success(page);
    }

    @Operation(summary = "参数-新增")
    @PostMapping("/arg/insert")
    public ResultModel<?> argInsert(@RequestBody @Valid DefineFormulaArg arg) {
        argMapper.insert(arg);
        return ResultModel.success();
    }

    @Operation(summary = "参数-修改全部时间类型")
    @PostMapping("/updateByIdAll")
    public ResultModel<?> updateByIdAll(@RequestBody @Valid DefineFormulaArg meas) {
        argMapper.updateById(meas);
        var set = EnumSet.allOf(TimeType.class);
        var defineMeas = argMapper.listByKey(null, null, meas.getOutKey());
        for (var define : defineMeas) {
            set.remove(define.getTimeType());
        }
        for (var type : set) {
            meas.setId(null);
            meas.setTimeType(type);
            argMapper.insert(meas);
        }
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
