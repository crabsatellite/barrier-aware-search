import Mathlib.Tactic

namespace Selection
open Finset
variable {α : Type} [DecidableEq α]

/-- The rejected set is the union of the rejected classes. -/
theorem orbit_mass (classes : Finset α) (rejected : Finset α) (size : α → ℕ)
    (sub : rejected ⊆ classes) (half : rejected.card ≤ 308063)
    (bounded : ∀ i ∈ classes, size i ≤ 7680)
    (total : ∑ i ∈ classes, size i = 4294967296) :
    1929043456 ≤ ∑ i ∈ classes \ rejected, size i := by
  have a : (∑ i ∈ rejected, size i) ≤ 308063 * 7680 := by
    calc
      _ ≤ ∑ _i ∈ rejected, (7680 : ℕ) := Finset.sum_le_sum (fun i hi => bounded i (sub hi))
      _ = rejected.card * 7680 := by simp
      _ ≤ _ := Nat.mul_le_mul_right _ half
  have b := Finset.sum_sdiff sub (f := size)
  omega

theorem free_count (n : ℕ) (h : n ≤ 616126)
    (cover : 4294967296 ≤ n * 7680 + (616126 - n) * 3840) :
    308063 ≤ n := by omega

theorem equality_case (classes rejected : Finset α) (size : α → ℕ)
    (sub : rejected ⊆ classes) (count : rejected.card = 308063)
    (large : ∀ i ∈ rejected, size i = 7680)
    (total : ∑ i ∈ classes, size i = 4294967296) :
    (∑ i ∈ classes \ rejected, size i) = 1929043456 := by
  have a : (∑ i ∈ rejected, size i) = 308063 * 7680 := by
    calc
      _ = ∑ _i ∈ rejected, (7680 : ℕ) := Finset.sum_congr rfl large
      _ = _ := by simp [count]
  have b := Finset.sum_sdiff sub (f := size)
  omega

theorem decision_cost (i j : Finset α) (lower : 1929043456 ≤ j.card) :
    1929043456 ≤ i.card + (j \ i).card := by
  have h : j ⊆ i ∪ (j \ i) := by
    intro a ha
    by_cases hi : a ∈ i <;> simp [hi, ha]
  exact lower.trans ((Finset.card_le_card h).trans (Finset.card_union_le _ _))

theorem finite_sensitivity (a : Fin 32 → Fin 5 → ℚ) :
    (∑ x, ∑ i, a x i) / 32 = ∑ i, (∑ x, a x i) / 32 := by
  rw [Finset.sum_comm, Finset.sum_div]

theorem equal_score (x z : ℝ) :
    x + z/5 - z/5 = x + x*z/5 - x*z/5 ∧
    (5:ℝ)/7 < 4/5 ∧ (4:ℝ)/5 < 6/7 := by
  constructor
  · ring
  · norm_num

/-- Per coordinate, with h the conditional mean displacement, s the
    conditional innovation variance, loss the variance removed by conditioning. -/
theorem second_moment (v h s loss : ℝ) :
    let plus := (v+h)^2+s
    let minus := (v-h)^2+s
    let cut := v^2+s+loss
    (plus-minus)/4 = v*h ∧ (plus+minus)/2-cut = h^2-loss := by
  dsimp
  constructor <;> ring

theorem two_order (x y : ℝ) :
    max (x^2) (y^2) = (x^2+y^2+|(x-y)*(x+y)|)/2 ∧
    min (x^2) (y^2) = (x^2+y^2-|(x-y)*(x+y)|)/2 := by
  rw [show (x-y)*(x+y) = x^2-y^2 by ring]
  rcases le_total (x^2) (y^2) with h|h
  · rw [max_eq_right h, min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    constructor <;> ring
  · rw [max_eq_left h, min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
    constructor <;> ring
end Selection

#print axioms Selection.orbit_mass
#print axioms Selection.free_count
#print axioms Selection.equality_case
#print axioms Selection.decision_cost
#print axioms Selection.finite_sensitivity
#print axioms Selection.equal_score
#print axioms Selection.second_moment
#print axioms Selection.two_order
