import numpy as np
import pytest
from numpy.testing import assert_allclose

import astropy.units as u

from roentgen.absorption import mcmaster
from roentgen.absorption.cross_section_database import NISTDatabase
from roentgen.absorption.material import MassAttenuationCoefficient

not_real_materials = ["adamantium", "ice-nine", "kryptonite", "redstone", "unobtainium"]


@pytest.mark.parametrize("z", [14, np.int64(14)])
@pytest.mark.parametrize("energy", [30 * u.keV, [20, 30] * u.keV])
def test_nist_atomic_number(z, energy):
    database = NISTDatabase()
    assert_allclose(database.total(z, energy), database.total("Si", energy))


@pytest.mark.parametrize("z", [0, 99])
def test_nist_unknown_atomic_number(z):
    with pytest.raises(ValueError, match="Unknown atomic number"):
        NISTDatabase().total(z, 30 * u.keV)


@pytest.mark.parametrize("energy", [1 * u.keV, [1, 2] * u.keV])
def test_mcmaster_missing_photoelectric_fit(energy):
    with pytest.raises(ValueError, match="No McMaster photoelectric fit for z=60"):
        mcmaster.total_mass_attenuation("Nd", energy)


def test_mcmaster_first_fitted_edge():
    edge = mcmaster._coef_table.loc[60]["edge1"]
    assert mcmaster.photoelectric_mass_attenuation("Nd", edge * u.keV).value > 0


def test_interpolate_matches_at_data():
    for this_element in ["Te", "Si", "Ge", "cdte"]:
        te = MassAttenuationCoefficient(this_element)
        assert_allclose(te.data, te.func(te.energy))

        # now change one point and make sure it no longer works
        te.energy[0] = 10 * u.keV
        with pytest.raises(AssertionError):
            assert_allclose(te.data, te.func(te.energy))


@pytest.mark.parametrize("element", not_real_materials)
def test_nonexistent_material(element):
    with pytest.raises(ValueError):
        MassAttenuationCoefficient(element)


def test_repr_str():
    te = MassAttenuationCoefficient("Au")
    assert isinstance(te.__repr__(), str)
    assert isinstance(te.__str__(), str)
