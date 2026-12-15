#include <SeQuant/core/expr.hpp>
#include <SeQuant/core/index.hpp>
#include <SeQuant/core/io/format.hpp>
#include <SeQuant/core/optimize/optimize.hpp>
#include <SeQuant/core/tensor_network.hpp>
#include <SeQuant/core/wick.hpp>
#include <SeQuant/domain/mbpt/convention.hpp>
#include <SeQuant/domain/mbpt/op.hpp>
#include <SeQuant/domain/mbpt/rules/df.hpp>
#include <SeQuant/domain/mbpt/rules/thc.hpp>
#include <SeQuant/domain/mbpt/spin.hpp>
#include <SeQuant/domain/mbpt/vac_av.hpp>

#include <iostream>
#include <string>

int main() {
  using namespace sequant;
  using namespace sequant::mbpt;

  auto ibr = make_min_mr_spaces(SpinConvention::Default);
  add_df_spaces(ibr);
  add_thc_spaces(ibr);

  std::wcout << L"Registered spaces in MinimalMR + DF + THC:\n";
  for (const auto& sp : ibr->spaces()) {
    std::wcout << L"  label=" << sp.base_key()
               << L" type=" << sp.type().to_int32()
               << L" qns=" << sp.qns().to_int32()
               << L" size=" << sp.approximate_size() << L"\n";
  }

  set_default_context(Context(ibr, Vacuum::SingleProduct, IndexSpaceMetric::Unit,
                              BraKetSymmetry::Conjugate, SPBasis::Spinor));

  // Probe 1: First-principles Wick expansion of closed-virtual double excitation residual:
  //   R^{a1 a2}_{i1 i2} = <0| A^{i1 i2}_{a1 a2} (H_1 + H_2) T_2 |0>
  // Purely from second-quantized operators — ZERO hardcoded tensor terms!
  auto H_op = op::tensor::H(2);
  auto T2_op = op::tensor::t(2);
  auto P2_op = op::tensor::A(nₚ(-2), nₕ(-2));
  auto raw_res = vac_av(P2_op * H_op * T2_op);
  auto sf_res = closed_shell_spintrace(raw_res);
  canonicalize(sf_res);
  std::wcout << L"\n[Wick -> SpinTraced] <0| A_2 (H1+H2) T_2 |0> has "
             << (sf_res.is<Sum>() ? sf_res.as<Sum>().summands().size() : 1)
             << L" spin-free terms:\n";
  std::wcout << to_latex(sf_res) << L"\n";

  // Probe 2: Apply native mbpt::density_fit and mbpt::tensor_hypercontract to a single 2-e term!
  IndexSpace df_sp, thc_sp;
  for (const auto& sp : ibr->spaces()) {
    if (sp.qns().to_int32() & static_cast<int>(TensorFactorizationQNS::df)) df_sp = sp;
    if (sp.qns().to_int32() & static_cast<int>(TensorFactorizationQNS::thc)) thc_sp = sp;
  }
  std::wcout << L"\nDetected DF space=" << df_sp.base_key()
             << L", THC space=" << thc_sp.base_key() << L"\n";

  if (sf_res.is<Sum>()) {
    for (const auto& term : sf_res.as<Sum>().summands()) {
      std::wstring lat = to_latex(term);
      if (lat.find(L"g") != std::wstring::npos) {
        auto df_t = density_fit(term, df_sp, L"g", L"B");
        auto thc_t = tensor_hypercontract(term, thc_sp, L"g", L"X", L"Z");
        std::wcout << L"\nSample 2-e term:\n"
                   << L"  RAW: " << to_latex(term) << L"\n"
                   << L"  DF : " << to_latex(df_t) << L"\n"
                   << L"  THC: " << to_latex(thc_t) << L"\n";
        break;
      }
    }
  }
  return 0;
}
