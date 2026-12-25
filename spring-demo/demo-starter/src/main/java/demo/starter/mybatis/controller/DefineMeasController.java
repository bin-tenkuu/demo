package demo.starter.mybatis.controller;

import demo.core.enums.TimeType;
import demo.core.model.ChartModel;
import demo.core.model.RequestModel;
import demo.core.model.ResultModel;
import demo.starter.mybatis.entity.DefineMeas;
import demo.starter.mybatis.mapper.DefineMeasMapper;
import demo.starter.mybatis.query.DefineMeasQuery;
import demo.starter.mybatis.service.FormulaService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import lombok.RequiredArgsConstructor;
import org.springframework.web.bind.annotation.*;

import java.time.LocalDateTime;
import java.util.*;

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
    private final FormulaService formulaService;

    @Operation(summary = "查询")
    @PostMapping("/page")
    public ResultModel<List<DefineMeas>> page(@RequestBody DefineMeasQuery query) {
        var page = mapper.selectPage(query.toPage(), query.toQuery());
        return ResultModel.success(page);
    }

    @Operation(summary = "新增")
    @PostMapping("/insert")
    public ResultModel<?> insert(@RequestBody @Valid DefineMeas meas) {
        mapper.insert(meas);
        formulaService.putMeas(meas);
        return ResultModel.success();
    }

    @Operation(summary = "修改")
    @PostMapping("/update")
    public ResultModel<?> update(@RequestBody @Valid DefineMeas meas) {
        var old = mapper.selectById(meas.getId());
        if (old == null) {
            return ResultModel.fail("id 未找到");
        }
        formulaService.clearMeas(old);
        mapper.updateById(meas);
        formulaService.putMeas(meas);
        return ResultModel.success();
    }

    @Operation(summary = "生成同测点ID")
    @PostMapping("/updateByMeasKey")
    public ResultModel<?> updateByMeasKey(@RequestBody @Valid RequestModel<Long> model) {
        var id = model.getData();
        var meas = mapper.selectById(id);
        var set = EnumSet.allOf(TimeType.class);
        var defineMeas = mapper.listByMeasKey(meas.getMeasKey());
        for (var define : defineMeas) {
            set.remove(define.getTimeType());
        }
        for (var type : set) {
            meas = meas.clone();
            meas.setId(null);
            meas.setTimeType(type);
            mapper.insert(meas);
            formulaService.putMeas(meas);
        }
        return ResultModel.success();
    }

    @Operation(summary = "删除")
    @PostMapping("/delete")
    public ResultModel<?> delete(@RequestBody @Valid RequestModel<Long> model) {
        var id = model.getData();
        var meas = mapper.selectById(id);
        mapper.deleteById(id);
        formulaService.clearMeas(meas);
        return ResultModel.success();
    }

    @Operation(summary = "删除同测点ID")
    @PostMapping("/deleteByMeasKey")
    public ResultModel<?> deleteByMeasKey(@RequestBody @Valid RequestModel<String> model) {
        var measKey = model.getData();
        for (var defineMeas : mapper.listByMeasKey(measKey)) {
            mapper.deleteById(defineMeas);
            formulaService.clearMeas(defineMeas);
        }
        return ResultModel.success();
    }

    @Operation(summary = "已定义测点，filter=true时去除已在公式定义绑定输出的测点")
    @GetMapping("/measKyes")
    public ResultModel<Map<String, String>> measKeys(
            @RequestParam Boolean filter,
            @RequestParam TimeType timeType
    ) {
        var list = mapper.listMeasKeyName(timeType);
        var map = new HashMap<String, String>(list.size());
        for (var meas : list) {
            map.put(meas.getMeasKey(), meas.getName());
        }
        if (filter) {
            var usedList = mapper.listUsedMeasKey(timeType);
            usedList.forEach(map::remove);
        }
        return ResultModel.success(map);
    }

    @Operation(summary = "查看数据")
    @GetMapping("/listByTime")
    public ResultModel<ChartModel> listByTime(
            @RequestParam String measKey,
            @RequestParam TimeType timeType,
            @RequestParam LocalDateTime start,
            @RequestParam LocalDateTime end
    ) {
        var define = formulaService.findMeas(measKey, timeType);
        if (define == null) {
            return ResultModel.fail("未找到测点定义");
        }
        timeType.toList(start, end);
        var curr = timeType.truncatedTo(start);
        var map = formulaService.getByTime(define, curr, end);
        var times = new ArrayList<LocalDateTime>();
        var values = new ArrayList<Double>();
        for (; curr.isBefore(end); curr = timeType.addTo(curr)) {
            times.add(curr);
            var value = map.get(curr);
            values.add(value == null ? null : value.getValue());
        }
        var model = new ChartModel("measKey");
        model.setXsTime(timeType, times);
        model.add(measKey, values);
        return ResultModel.success(model);
    }

}
