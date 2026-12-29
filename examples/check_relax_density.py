"""End-to-end density hand-off check using pw.x, hp.x and a local AiiDA profile."""

import re
import sys
from importlib.metadata import version

import numpy as np
from aiida import load_profile, orm
from aiida.common import LinkType
from aiida.engine import run
from aiida_quantumespresso.common.types import ElectronicType, RelaxType, SpinType
from aiida_quantumespresso.data.hubbard_structure import HubbardStructureData

from aiida_hubbard.workflows.hubbard import SelfConsistentHubbardWorkChain


def get_builder(magnetic):
    """Use the upstream LiCoO2 cell or a spin-polarized two-atom MnO smoke test."""
    if magnetic:
        # A single Mn site is sufficient to check both spin channels. This is not a ground-state model.
        h = 2.22
        structure = orm.StructureData(cell=[[0, h, h], [h, 0, h], [h, h, 0]])
        structure.append_atom(position=(0, 0, 0), symbols='Mn')
        structure.append_atom(position=(h, h, h), symbols='O')
    else:
        a, b, c, d = 1.40803, 0.81293, 4.68453, 1.62585
        structure = orm.StructureData(cell=[[a, -b, c], [0.0, d, c], [-a, -b, c]])
        for symbol, z in [('Co', 0), ('O', 3.6608), ('O', 10.392), ('Li', 7.0268)]:
            structure.append_atom(position=(0, 0, z), symbols=symbol)
    hubbard = HubbardStructureData.from_structure(structure)
    hubbard.initialize_onsites_hubbard('Mn' if magnetic else 'Co', '3d', 5.0)

    pw = {'kpoints_distance': 100.0, 'pw': {'parameters': {'SYSTEM': {'ecutwfc': 30.0, 'ecutrho': 240.0}}}}
    if magnetic:
        # Sample the MnO response beyond Gamma and use the pseudopotential family's cutoffs.
        pw = {'kpoints_distance': 1.3}
    builder = SelfConsistentHubbardWorkChain.get_builder_from_protocol(
        pw_code=orm.load_code('pw@localhost'),
        hp_code=orm.load_code('hp@localhost'),
        hubbard_structure=hubbard,
        protocol='fast',
        electronic_type=ElectronicType.METAL if magnetic else ElectronicType.INSULATOR,
        spin_type=SpinType.COLLINEAR if magnetic else SpinType.NONE,
        initial_magnetic_moments={'Mn': 5.0, 'O': 0.0} if magnetic else None,
        relax_type=RelaxType.POSITIONS,
        overrides={
            'reuse_relax_density': True,
            'clean_workdir': True,
            'meta_convergence': False,
            'relax': {'base_relax': {'kpoints_distance': 100.0} if magnetic else pw},
            'scf': pw,
            'hubbard': {
                'qpoints_distance': pw['kpoints_distance'],
                'parallelize_atoms': False,
                'parallelize_qpoints': False,
            },
        },
    )
    builder.relax.pop('base_init_relax', None)
    return builder


def stdout(calc):
    return calc.outputs.retrieved.base.repository.get_object_content(calc.get_option('output_filename'))


def occupations(output, index, nspin):
    """Return the trace(s) and printed 5 x 5 ns matrix for each spin channel on site 1."""
    blocks = re.split(r'Tr\[ns\(\s*1\)\](?: \(up, down, total\))?\s*=', output)[1:]
    assert blocks, 'No 3d occupations in pw.x output'
    block = blocks[index]
    trace = np.array(block.splitlines()[0].split(), dtype=float)
    matrices = block.split('occupation matrix ns (before diag.):')[1:]
    matrix = np.array([[line.split() for line in m.strip().splitlines()[:5]] for m in matrices], dtype=float)
    assert matrix.shape == (nspin, 5, 5), matrix.shape
    return trace, matrix


def compare_with_atomic_start(smear, first, relax_matrix, nspin):
    """Repeat the first SCF at the identical geometry with the atomic initial guess."""
    builder = smear.get_builder_restart()
    builder.pw.pop('parent_folder')
    parameters = builder.pw.parameters.get_dict()
    parameters['ELECTRONS']['startingpot'] = 'atomic'
    builder.pw.parameters = orm.Dict(parameters)
    builder.clean_workdir = orm.Bool(True)
    _, control = run.get_node(builder)
    assert control.is_finished_ok, control.exit_message
    atomic = min((c for c in control.called if c.process_label == 'PwCalculation'), key=lambda c: c.pk)
    assert atomic.is_finished_ok and first.is_finished_ok
    assert 'parent_folder' not in atomic.inputs
    assert atomic.inputs.structure.uuid == first.inputs.structure.uuid
    assert atomic.inputs.code.uuid == first.inputs.code.uuid
    assert atomic.inputs.kpoints.get_kpoints_mesh() == first.inputs.kpoints.get_kpoints_mesh()
    assert {k: v.uuid for k, v in atomic.inputs.pseudos.items()} == {k: v.uuid for k, v in first.inputs.pseudos.items()}
    atomic_inputs = atomic.inputs.parameters.get_dict()
    file_inputs = first.inputs.parameters.get_dict()
    assert atomic_inputs['ELECTRONS'].pop('startingpot') == 'atomic'
    assert file_inputs['ELECTRONS'].pop('startingpot') == 'file'
    assert atomic_inputs == file_inputs
    assert 'The initial density is read from file' not in stdout(atomic)
    print('Same structure, k mesh, pseudopotentials, code and remaining input parameters: verified')
    for label, calculation in [('atomic', atomic), ('file', first)]:
        output = stdout(calculation)
        initial_trace, initial_matrix = occupations(output, 0, nspin)
        final_trace, final_matrix = occupations(output, -1, nspin)
        result = calculation.outputs.output_parameters.get_dict()
        print(label, 'initial Tr[ns] =', initial_trace, 'final Tr[ns] =', final_trace)
        print(label, 'maximum initial matrix change from relaxation =', np.max(abs(initial_matrix - relax_matrix)))
        print(label, 'final SCF energy =', result['energy'], result.get('energy_units', 'eV'))
        print(label, 'SCF iterations =', result.get('number_of_scf_iterations'))
    _, end_atomic = occupations(stdout(atomic), -1, nspin)
    _, end_file = occupations(stdout(first), -1, nspin)
    print('Maximum difference between final printed matrices:', np.max(abs(end_atomic - end_file)))


def check():
    load_profile()
    for package in ['aiida-core', 'aiida-quantumespresso', 'aiida-hubbard']:
        print(package, version(package))
    magnetic = 'MnO' in sys.argv
    _, node = run.get_node(get_builder(magnetic))
    print('SelfConsistentHubbardWorkChain exit status:', node.exit_status)
    for child in sorted(node.called_descendants, key=lambda p: p.pk):
        print(child.pk, child.process_label, child.exit_status, child.exit_message or '')
        if child.process_label == 'PwCalculation' and child.is_finished_ok:
            lines = stdout(child).splitlines()
            print(
                [
                    line.strip()
                    for line in lines
                    if 'Program PWSCF' in line or 'initial density' in line or 'Cannot read rho' in line
                ]
            )
        elif child.is_failed and isinstance(child, orm.CalcJobNode) and 'retrieved' in child.outputs:
            print(stdout(child)[-1200:])
        if child.process_label == 'HpCalculation':
            print('q-mesh:', child.inputs.qpoints.get_kpoints_mesh()[0])
            files = child.outputs.retrieved.base.repository
            for filename in files.list_object_names():
                if 'Hubbard_parameters' in filename:
                    print(files.get_object_content(filename)[:850])
    calls = {link.link_label: link.node for link in node.base.links.get_outgoing(link_type=LinkType.CALL_WORK).all()}
    relax = calls['iteration_01_relax']
    smear = calls['iteration_01_scf_smearing']
    first = min((child for child in smear.called if child.process_label == 'PwCalculation'), key=lambda child: child.pk)
    parent = relax.outputs.remote_folder
    print('Relaxation k-mesh:', parent.creator.inputs.kpoints.get_kpoints_mesh()[0])
    print('SCF k-mesh:', first.inputs.kpoints.get_kpoints_mesh()[0])
    assert not relax.inputs.clean_workdir.value
    assert first.inputs.parent_folder.uuid == parent.uuid
    assert first.inputs.structure.uuid == relax.outputs.output_structure.uuid
    parameters = first.inputs.parameters.get_dict()
    assert parameters['CONTROL']['calculation'] == 'scf'
    assert parameters['CONTROL']['restart_mode'] == 'from_scratch'
    assert parameters['ELECTRONS']['startingpot'] == 'file'
    assert 'startingwfc' not in parameters['ELECTRONS']
    scf_text = stdout(first)
    assert 'The initial density is read from file' in scf_text
    assert 'Cannot read rho' not in scf_text
    nspin = parameters['SYSTEM'].get('nspin', 1)
    assert nspin == (2 if magnetic else 1)
    final_trace, final_matrix = occupations(stdout(parent.creator), -1, nspin)
    start_trace, start_matrix = occupations(scf_text, 0, nspin)
    print('3d Tr[ns]: relax final =', final_trace, 'SCF initial =', start_trace)
    print('Initial 3d matrices:', start_matrix)
    print('Largest absolute difference in printed 3d matrix:', np.max(abs(final_matrix - start_matrix)))
    np.testing.assert_allclose(start_trace, final_trace, atol=1e-5, rtol=0)
    np.testing.assert_allclose(start_matrix, final_matrix, atol=1e-3, rtol=0)
    assert node.is_finished_ok, node.exit_message
    assert parent.is_cleaned, 'The relaxed density should be cleaned at the end of the iteration'
    print('Relax folder cleaned:', parent.is_cleaned)
    print('One-iteration U (eV):', node.outputs.hubbard_structure.hubbard.parameters[0].value)
    print('Relaxation density and Hubbard occupations verified.')
    compare_with_atomic_start(smear, first, final_matrix, nspin)


if __name__ == '__main__':
    check()
